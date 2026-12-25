"""Independent ensemble live research; base checkpoints are read-only."""
from framework.device import device_call, device_scope, on_device, model_inputs
from framework.forecast_context import input_shape, latest, warmup
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from collections import deque
import numpy as np
import pandas as pd
import requests
import time
from framework.live import (make_features, reconstruct, append, snapshot, diagnostics,
    restore, ask_analytics, ask_price_api, load_price_apis, fetch_chart_price, fetch_developing,
    forecast_chart, draw)
from framework.registry import read, digest, SUITE_REPORT_DIR


@on_device('model loading')
def discover_experts(root, *, offline_only=False):
    from framework.model import get_builder
    from tensorflow import keras
    experts=[]
    from framework.experiment_paths import folders
    for path in sorted(p/'model.keras' for p in folders(root) if (p/'model.keras').is_file()
                       and (not offline_only or p.parent == Path(root)/'offline')):
        folder=path.parent
        if folder.name == SUITE_REPORT_DIR: continue
        try:
            if read(folder/'status.json')['status']!='completed': continue
            cfg=SimpleNamespace(**read(folder/'config.json'))
            meta=read(folder/'preprocessing.json'); scale=read(folder/'target_scaling.json')
            if cfg.horizon<1 or any(meta[k]!=getattr(cfg,k) for k in ('target','normalization','horizon')) or scale['target']!=cfg.target: raise ValueError('metadata mismatch')
            if meta.get('lookback',1)!=getattr(cfg,'lookback',1): raise ValueError('lookback metadata mismatch')
            n=len(meta['features']); center=np.asarray(meta['center']); width=np.asarray(meta['scale'])
            if not n or center.shape!=(n,) or width.shape!=(n,) or not np.isfinite(center).all() or not np.isfinite(width).all() or np.any(width<=0) or not np.isfinite([scale['center'],scale['scale']]).all() or scale['scale']<=0: raise ValueError('invalid scaling')
            manifest=folder/'model_manifest.json'
            if manifest.exists() and any(digest(folder/k)!=v for k,v in read(manifest)['sha256'].items()): raise ValueError('manifest mismatch')
            get_builder(cfg.model)
            model=keras.models.load_model(path,compile=False)
            if tuple(model.input_shape[1:])!=input_shape(n,cfg): raise ValueError('input mismatch')
            identity=dict(id=folder.name,horizon=cfg.horizon,model=digest(path),preprocessing=digest(folder/'preprocessing.json'),scaling=digest(folder/'target_scaling.json'))
            experts.append(SimpleNamespace(id=folder.name,label=getattr(cfg,'exp_name',None) or folder.name,cfg=cfg,meta=meta,scale=scale,model=model,identity=identity))
        except Exception as exc: print(f'Skipping {folder.name}: {exc}',file=sys.stderr)
    if not experts: raise ValueError('No usable completed base models')
    return experts


def mean_price(prices,horizons,horizon,current=None):
    p=np.asarray(prices,dtype=float); h=np.asarray(horizons,dtype=float)
    if p.ndim!=1 or p.shape!=h.shape or not len(p) or not np.isfinite(p).all() or not np.isfinite(h).all() or np.any(p<=0) or np.any(h<=0) or horizon<=0:
        raise ValueError('Invalid ensemble inputs')
    if np.all(h==horizon): return float(p.mean())
    if current is None or not np.isfinite(current) or current<=0: raise ValueError('Mixed horizons require positive current price')
    return float(current*np.exp(horizon*np.mean(np.log(p/current)/h)))


def fusion_inputs(prices,current):
    return np.asarray(prices,dtype=float)/np.asarray(current,dtype=float)[...,None]-1


@on_device('fusion training')
def fit_fusion(root,experts,horizon,run,loss=None):
    from tensorflow import keras
    from framework.offline_fusion import offline_rows
    from framework.losses import get_loss, choose_fusion_loss
    loss = run.cfg.fusion_loss if loss is None else loss
    objective = get_loss(loss)
    run.save("fusion_objective.json", {"loss": loss})
    run.logger.info("Fusion objective: %s", loss)
    run.logger.info("Training learned fusion from held-out historical expert predictions")
    (x,y,c),(vx,vy,vc)=offline_rows(root,experts,horizon,run)
    center=x.mean(0); scale=np.maximum(x.std(0),1e-8); yc=float(y.mean()); ys=max(float(y.std()),1e-8)
    keras.utils.set_random_seed(42)
    model=keras.Sequential([keras.layers.Input((x.shape[1],)),keras.layers.Dense(16,activation='elu'),keras.layers.Dense(1)])
    model.compile(optimizer='adam',loss=objective)
    model.fit((x-center)/scale,(y-yc)/ys,validation_data=((vx-center)/scale,(vy-yc)/ys),epochs=run.cfg.fusion_epochs,batch_size=run.cfg.fusion_batch_size,shuffle=False,verbose=0,callbacks=[keras.callbacks.EarlyStopping(patience=run.cfg.fusion_patience,restore_best_weights=True)])
    pred=device_call('forecast inference', model.predict, (vx-center)/scale,verbose=0).reshape(-1)*ys+yc
    run.save('fusion_validation.json',dict(train_rows=len(x),validation_rows=len(vx),mae=float(np.mean(abs(pred-vy)*vc)),persistence_mae=float(np.mean(abs(vy)*vc))))
    model.save(run.path/'fusion.keras'); run.save('fusion_scaling.json',dict(center=center.tolist(),scale=scale.tolist(),target_center=yc,target_scale=ys))
    return lambda prices,current: float(current*(1+float(np.asarray(device_call('forecast inference', model, model_inputs(model, ((fusion_inputs(prices,current)-center)/scale)[None,:]), training=False)).reshape(-1)[0])*ys+yc))


@on_device('model loading')
def load_fusion(folder):
    from tensorflow import keras
    from framework.losses import register_losses
    register_losses()
    model=keras.models.load_model(folder/'fusion.keras',compile=False)
    scale=read(folder/'fusion_scaling.json')
    center=np.asarray(scale['center']); width=np.asarray(scale['scale'])
    yc=scale['target_center']; ys=scale['target_scale']
    return lambda prices,current: float(current*(1+float(np.asarray(device_call('forecast inference', model, model_inputs(model, ((fusion_inputs(prices,current)-center)/width)[None,:]), training=False)).reshape(-1)[0])*ys+yc))


@on_device('live fusion initialization')
def initialize_live_fusion(experts, horizon, run, loss=None):
    from tensorflow import keras
    from framework.losses import get_loss, choose_fusion_loss
    loss = run.cfg.fusion_loss if loss is None else loss
    n = len(experts)
    keras.utils.set_random_seed(42)
    inputs = keras.Input(shape=(n,))
    hidden = keras.layers.Dense(16, activation='elu')(inputs)
    correction = keras.layers.Dense(1, kernel_initializer='zeros',
                                    bias_initializer='zeros')(hidden)
    horizons = np.asarray([e.cfg.horizon for e in experts], dtype='float32')
    if np.all(horizons == horizon):
        baseline = keras.layers.Dense(1, use_bias=False, trainable=False,
            kernel_initializer=keras.initializers.Constant(1.0/n))(inputs)
    else:
        # Exactly the existing mean_price mixed-horizon convention.
        log_returns = keras.ops.log1p(inputs)
        weights = (horizon / horizons / n).reshape(n, 1)
        baseline = keras.ops.expm1(keras.layers.Dense(1, use_bias=False,
            trainable=False, kernel_initializer=keras.initializers.Constant(weights))(log_returns))
    model = keras.Model(inputs, keras.layers.Add()([baseline, correction]))
    model.compile(optimizer='adam', loss=get_loss(loss))
    model.optimizer.build(model.trainable_variables)
    scale = dict(center=[0.0]*n, scale=[1.0]*n, target_center=0.0, target_scale=1.0)
    run.save('fusion_objective.json', {'loss': loss})
    run.save('fusion_scaling.json', scale)
    model.save(run.path/'fusion.keras')
    run.logger.info('Live fusion initialized at mean; learning from matured live forecasts only')
    return model, scale


class LiveTrainableFusion:
    def __init__(self, model, scale):
        self.model = model
        self.center = np.asarray(scale['center'])
        self.width = np.asarray(scale['scale'])
        self.yc = scale['target_center']
        self.ys = scale['target_scale']
        self.dirty = False
        self.lr_policy = None
        self.lr_state = None
        self.lr_scores = {}

    def configure_lr(self, policy, settings, base, saved=None):
        from framework.online_scheduler import initial, validate
        validate(policy)
        self.lr_policy = policy
        self.lr_settings = settings
        self.lr_base = base
        self.lr_state = saved['state'] if saved else initial(base)
        self.lr_scores = saved['scores'] if saved else {}
        self.lr_totals = saved['totals'] if saved else [0, 0., 0.]
        if saved and saved['iteration'] != int(self.model.optimizer.iterations.numpy()):
            raise ValueError('Live fusion scheduler checkpoint mismatch')
        self.model.optimizer.learning_rate.assign(self.lr_state['lr'])

    def scheduler_snapshot(self):
        if self.lr_policy is None: return None
        return dict(policy=self.lr_policy, settings=self.lr_settings, base=self.lr_base,
                    state=self.lr_state, scores=self.lr_scores, totals=self.lr_totals,
                    iteration=int(self.model.optimizer.iterations.numpy()))

    def inputs(self, prices, current):
        return ((fusion_inputs(prices,current)-self.center)/self.width).astype('float32')[None,:]

    def __call__(self, prices, current):
        x = model_inputs(self.model, self.inputs(prices,current))
        raw = float(np.asarray(device_call('forecast inference', self.model, x, training=False)).reshape(-1)[0])
        return float(current*(1+raw*self.ys+self.yc))

    def learn(self, row, actual):
        x = model_inputs(self.model, self.inputs(json.loads(row['expert_prices']), row['current']))
        y = np.asarray([[(actual/row['current']-1-self.yc)/self.ys]], dtype='float32')
        if self.lr_policy is not None:
            from framework.online_scheduler import observe, advance, reinforcement_advance
            generation = int(self.model.optimizer.iterations.numpy())
            observe(self.lr_totals, row['predicted'], actual, row['current'])
            if self.lr_policy['online_lr_scheduler'] == 'reinforcement':
                if 'fusion_generation' in row:
                    bucket = self.lr_scores.setdefault(str(row['fusion_generation']), [0, 0., 0.])
                    observe(bucket, row['predicted'], actual, row['current'])
                lr = reinforcement_advance(self.lr_state, self.lr_scores, self.lr_base,
                                           self.lr_policy, self.lr_settings, generation+1)
                start = self.lr_state.get('rl_start_generation', 0)
                self.lr_scores = {k:v for k,v in self.lr_scores.items() if int(k)>=start}
            else:
                lr = advance(self.lr_state, self.lr_totals, self.lr_base, self.lr_policy)
            self.model.optimizer.learning_rate.assign(lr)
        device_call('live fusion training', self.model.train_on_batch, x, y)
        self.dirty = True

    def checkpoint(self, folder):
        if self.dirty:
            tmp = folder/'fusion.next.keras'
            self.model.save(tmp)
            tmp.replace(folder/'fusion.keras')
            self.dirty = False


@on_device('live fusion loading')
def recover_live_fusion(folder):
    from tensorflow import keras
    from framework.losses import register_losses
    register_losses()
    model = keras.models.load_model(folder/'fusion.keras', compile=True)
    if model.optimizer is None:
        raise ValueError('Saved fusion optimizer unavailable')
    return LiveTrainableFusion(model, read(folder/'fusion_scaling.json'))


class EnsembleEngine:
    def __init__(self,experts,horizon,method,window,minimum,fusion=None):
        self.experts=experts; self.horizon=horizon; self.method=method; self.fusion=fusion
        self.history=deque(maxlen=window); self.minimum=minimum; self.pending={}; self.last=0
        self.native_pending=[]; self.native_stats={e.id:[0,0.,0.] for e in experts}
    def predict(self,frame,issue):
        if issue<=self.last: return None
        current=float(frame.Close.iloc[-1]); prices=[]; cache={}; max_feature=0.
        for e in self.experts:
            key=(e.cfg.feature_set,warmup(e.cfg))
            if key not in cache: cache[key]=make_features(frame.tail(key[1]),e.cfg.feature_set)
            f=cache[key]
            if list(f.columns)!=e.meta['features']: raise ValueError('Feature mismatch: '+e.id)
            x=latest(f,e.cfg,e.meta)
            if not np.isfinite(x).all(): raise ValueError('Invalid features: '+e.id)
            max_feature=max(max_feature,float(np.max(abs(x))))
            raw=float(np.asarray(device_call('forecast inference', e.model, model_inputs(e.model, x.astype('float32')[None,:]), training=False)).reshape(-1)[0])
            p=float(reconstruct(current,raw*e.scale['scale']+e.scale['center'],e.cfg.target))
            if not np.isfinite(p) or p<=0: raise ValueError('Invalid prediction: '+e.id)
            prices.append(p)
        p=mean_price(prices,[e.cfg.horizon for e in self.experts],self.horizon,current) if self.method=='mean' else self.fusion(prices,current)
        if not np.isfinite(p) or p<=0: raise ValueError('Invalid ensemble prediction')
        correction=float(np.mean(self.history)) if len(self.history)>=self.minimum else 0.
        row=dict(issue_utc=issue,target_utc=issue+60*self.horizon,current=current,predicted=p,persistence=current,bias_corrected=max(p+correction,1e-6),affine_corrected=p,alpha=1.,bias_return=correction/current,intercept=0.,matured_count=len(self.history),max_abs_normalized_feature=max_feature,bias_correction_usd=correction,expert_prices=json.dumps(prices))
        if self.fusion is not None and getattr(self.fusion, 'lr_policy', None) is not None:
            row['fusion_generation'] = int(self.fusion.model.optimizer.iterations.numpy())
        self.pending[row['target_utc']]=row; self.last=issue
        for e,v in zip(self.experts,prices): self.native_pending.append(dict(model_id=e.id,horizon=e.cfg.horizon,issue_utc=issue,target_utc=issue+60*e.cfg.horizon,current=current,predicted=v))
        return row
    def mature_experts(self,issue,price,poll,run):
        pending=[]
        for r in self.native_pending:
            if r['target_utc']>issue: pending.append(r); continue
            if issue-r['target_utc']>max(2*poll,10): continue
            s=self.native_stats[r['model_id']]; s[0]+=1; s[1]+=abs(price-r['predicted']); s[2]+=abs(price-r['current'])
            append(run.path/'expert_scores.csv',dict(r,actual=price,actual_utc=issue))
        self.native_pending=pending


def info_box(ax,row,experts,method,horizon):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=10))
    prices=json.loads(row['expert_prices'])
    lines=[f'{method.title()} ensemble | {horizon} min']
    for e,p in zip(experts,prices):
        lines.append(f'{e.label} ({e.cfg.horizon}m): ${p:,.2f}')
    # Stack the expert information below the chart legend.
    x, y = .02, .98
    legend = ax.get_legend()
    if legend is not None:
        renderer = ax.figure.canvas.get_renderer()
        bounds = legend.get_window_extent(renderer)
        bounds = bounds.transformed(ax.transAxes.inverted())
        x = bounds.x0
        y = bounds.y0 - .025
    ax.text(x,y,'\n'.join(lines),transform=ax.transAxes,ha='left',va='top',fontsize=max(5,min(9,100/(len(lines)+1))),bbox=dict(boxstyle='round',facecolor='white',edgecolor='gray',alpha=.9),color='black',zorder=20)


STRATEGIES=('architectural','temporal','hybrid')


def architecture_key(e):
    return tuple(getattr(e.cfg,k,None) for k in ('model','heads','key_dim','blocks','ff_dim','activation','activation_res'))+(len(e.meta['features']),)


def eligible_groups(experts,strategy,horizon):
    groups={}
    for e in experts:
        if strategy=='architectural' and e.cfg.horizon!=horizon: continue
        key=architecture_key(e) if strategy=='temporal' else 'all'
        groups.setdefault(key,[]).append(e)
    def valid(group):
        hs={e.cfg.horizon for e in group}; arch={architecture_key(e) for e in group}
        return len(group)>=2 and (len(hs)==1 and len(arch)>=2 if strategy=='architectural' else len(hs)>=2 and len(arch)==1 if strategy=='temporal' else len(hs)>=2 and len(arch)>=2)
    return [g for g in groups.values() if valid(g)]


def choose_settings(experts,horizon,method,default_horizon,strategy=None,model_ids=None):
    interactive=sys.stdin.isatty()
    if not interactive and (method is None or strategy is None or not model_ids): raise ValueError('Missing required ensemble configuration: provide ensemble_method, ensemble_strategy and ensemble_models in YAML or CLI')
    if method is None: method=(input('Method: 1 Mean, 2 Learned [1]: ').strip() or '1') if interactive else '1'
    method={'1':'mean','2':'learned'}.get(method,method)
    if strategy is None: strategy=(input('Strategy: 1 Architectural, 2 Temporal, 3 Hybrid [1]: ').strip() or '1') if interactive else '1'
    strategy=dict(zip(('1','2','3'),STRATEGIES)).get(strategy,strategy)
    if method not in ('mean','learned') or strategy not in STRATEGIES: raise ValueError('Invalid ensemble settings')
    print('Available native horizons:',sorted({e.cfg.horizon for e in experts}))
    if horizon is None: horizon=int(input(f'Target horizon [{default_horizon}]: ').strip() or default_horizon) if interactive else default_horizon
    if horizon<1: raise ValueError('Target horizon must be positive')
    if model_ids:
        if len(set(model_ids))!=len(model_ids) or not set(model_ids)<={e.id for e in experts}: raise ValueError('Unknown or duplicate expert IDs')
        experts=[e for e in experts if e.id in model_ids]
    groups=eligible_groups(experts,strategy,horizon)
    if not groups: raise ValueError('No eligible expert combination for selected strategy and horizon')
    if len(groups)>1:
        if not interactive: raise ValueError('Multiple architecture groups; specify --ensemble-models')
        for i,g in enumerate(groups,1): print(i,architecture_key(g[0]),[e.id for e in g])
        index=int(input('Architecture group [1]: ').strip() or '1')
        if not 1<=index<=len(groups): raise ValueError('Invalid group')
        group=groups[index-1]
    else: group=groups[0]
    if model_ids and len(group)!=len(model_ids): raise ValueError('Explicit experts do not satisfy strategy')
    if interactive and not model_ids:
        for i,e in enumerate(group,1): print(f'{i}: {e.id} | {e.cfg.horizon}m | {architecture_key(e)}')
        choice=input('Expert numbers separated by spaces [all]: ').strip()
        if choice:
            indices=[int(v) for v in choice.split()]
            if len(set(indices))!=len(indices) or any(not 1<=i<=len(group) for i in indices): raise ValueError('Invalid expert selection')
            group=[e for i,e in enumerate(group,1) if i in indices]
            if not eligible_groups(group,strategy,horizon): raise ValueError('Selected experts do not satisfy strategy')
    return horizon,method,strategy,sorted(group,key=lambda e:e.id)


def run_live_ensemble(experts,cfg,run,window,minimum,method,root,poll=5,plot=True,limit=0,strategy="architectural", recovery=None, saved_config=None, lr_base=None):
    """Experimental rolling forecasts from developing OHLCV, causal dollar bias correction."""
    identity=dict(experts=[e.identity for e in experts],horizon=cfg.horizon,method=method,strategy=strategy)
    if recovery is not None and recovery["identity"] != identity: raise ValueError("Ensemble identity mismatch")
    if recovery is None: run.save("ensemble_models.json",identity)
    fusion = None
    if method == 'learned':
        if recovery is not None:
            fusion = recover_live_fusion(run.path)
        else:
            model, scale = initialize_live_fusion(experts, cfg.horizon, run, cfg.fusion_loss)
            fusion = LiveTrainableFusion(model, scale)
        from framework.online_scheduler import options
        saved_lr = recovery.get('fusion_lr') if recovery else None
        if saved_lr:
            fusion.configure_lr(saved_lr['policy'], saved_lr['settings'], saved_lr['base'], saved_lr)
        elif recovery is None and (cfg.online_lr_scheduler != 'constant' or lr_base is not None):
            fusion.configure_lr(options(cfg), dict(factors=cfg.rl_lr_factors, seed=cfg.seed,
                                alpha=cfg.rl_lr_alpha, epsilon=cfg.rl_lr_epsilon),
                                lr_base if lr_base is not None else 1e-5)
    engine=EnsembleEngine(experts,cfg.horizon,method,window,minimum,fusion)
    scored=deque(maxlen=300); observations=deque(maxlen=300); count=total=expired=0; sums=np.zeros(4)
    if recovery is not None:
        scored,count,total,sums=restore(engine,recovery,identity)
        engine.native_pending=recovery["native_pending"]; engine.native_stats=recovery["native_stats"]
        observations.extend(recovery["observations"]); expired=recovery["expired"]
        poll=saved_config["poll"]
        from framework.live import configured_display
        analytics,(provider,provider_url,provider_path)=configured_display(cfg,plot,recovery.get('chart_provider'),saved_config.get('analytics'))
    else:
        from framework.live import configured_display
        poll=getattr(cfg,'live_poll_seconds',poll)
        analytics,(provider,provider_url,provider_path)=configured_display(cfg,plot)
    initial=count
    run.logger.info('Actual chart price provider: %s', provider)
    fig = axes = None
    run.save('live_config.json',dict(source='Bitstamp BTC/USD developing OHLCV',live_mode='ensemble_rolling_v1',chart_source=provider,chart_price_path=provider_path,poll=poll,horizon_seconds=60*cfg.horizon,calibration="rolling_dollar_bias",calibration_window=window,calibration_minimum=minimum,training_mismatch=True,plot=plot,analytics=analytics))
    def checkpoint():
        if fusion is not None: fusion.checkpoint(run.path)
        state=snapshot(engine,scored,count,total,sums,identity)
        state.update(native_pending=engine.native_pending,native_stats=engine.native_stats,live_mode='ensemble_rolling_v1',observations=list(observations),expired=expired,chart_provider=provider)
        if fusion is not None: state['fusion_lr'] = fusion.scheduler_snapshot()
        run.save('live_state.json',state)
        run.save('expert_summary.json',{k:dict(matured=v[0],mae=v[1]/v[0] if v[0] else None,persistence_mae=v[2]/v[0] if v[0] else None) for k,v in engine.native_stats.items()})
        run.save('live_summary.json',dict(issued=count,matured=total,expired=expired,pending=len(engine.pending),mae=dict(zip(('raw','bias','affine','persistence'),(sums/total).tolist())) if total else None,recent_diagnostics=diagnostics(scored)))
    if plot:
        import matplotlib.pyplot as plt
        plt.ion()
        if analytics:
            fig,axes=plt.subplots(4,2,figsize=(14,10)); fig.subplots_adjust(hspace=.65,wspace=.32); fig.show()
        price_fig,price_ax=plt.subplots(num=f"Live ensemble forecast - Exp. Name: {getattr(run, 'exp_name', None) or getattr(run, 'id', 'Unnamed')}",figsize=(12,5)); price_fig.show()
    session=requests.Session(); checkpoint()
    try:
        while True:
            tick=time.monotonic()
            if plot and not plt.fignum_exists(price_fig.number): break
            if fig is not None and not plt.fignum_exists(fig.number):
                fig = axes = None
            try:
                frame=fetch_developing(session, max(warmup(e.cfg) for e in experts)) if any(warmup(e.cfg)>300 for e in experts) else fetch_developing(session)
                # Current price from the same exchange, sampled independently of OHLC refresh.
                response=session.get('https://www.bitstamp.net/api/v2/ticker/btcusd/',timeout=8); response.raise_for_status()
                price=float(response.json()['last']); issue=int(time.time())
                if not np.isfinite(price) or price<=0: raise ValueError('Invalid ticker price')
                if int(frame.Timestamp.iloc[-1])!=issue//60*60: raise ValueError('Current developing candle not available')
                # Incorporate the latest observed trade into the partial candle.
                i=frame.index[-1]; frame.loc[i,'Close']=price
                frame.loc[i,'High']=max(frame.loc[i,'High'],price); frame.loc[i,'Low']=min(frame.loc[i,'Low'],price)
                if issue<=engine.last: raise ValueError('Duplicate observation timestamp')
                # Selected provider is display-only; never feed it into model or scoring.
                chart_price=None; chart_time=None
                try:
                    chart_price=fetch_chart_price(session, provider_url, provider_path)
                    chart_time=time.time()
                except (ValueError,KeyError,TypeError,IndexError,requests.RequestException) as e:
                    run.logger.warning('%s chart observation unavailable: %s',provider,e)
                observations.append(dict(Timestamp=issue-60,Close=price,ChartPrice=chart_price,ChartTimestamp=chart_time,ChartProvider=provider))
                append(run.path/'live_chart_observations.csv',dict(observed_utc=chart_time,price=chart_price,provider=provider))
                append(run.path/'live_observations.csv',dict(observed_utc=issue,price=price))
                for target in sorted(list(engine.pending)):
                    if target>issue: break
                    r=engine.pending.pop(target)
                    if issue-target>max(2*poll,10): expired+=1; continue
                    r=dict(r,actual=price,actual_utc=issue,match_delay_seconds=issue-target)
                    engine.history.append(price-r['predicted'])
                    scored.append(r); total+=1
                    sums+=np.abs(np.array([r[k] for k in ('predicted','bias_corrected','affine_corrected','persistence')])-price)
                    append(run.path/'live_scores.csv',r)
                    if fusion is not None:
                        fusion.learn(r, price)
                        run.logger.info('Live fusion updated | matured target %s | optimizer iteration %d', target, int(fusion.model.optimizer.iterations.numpy()))
                engine.mature_experts(issue,price,poll,run)
                row=engine.predict(frame,issue=issue)
                if row:
                    row['poll_seconds']=poll; count+=1
                    append(run.path/'live_forecasts.csv',row); checkpoint()
                    run.logger.info('Rolling forecast %s -> %s | actual %.2f predicted %.2f | correction %+.2f | corrected %.2f | matured %d',issue,row['target_utc'],price,row['predicted'],row['bias_correction_usd'],row['bias_corrected'],total)
                    if plot:
                        try:
                            actual=pd.DataFrame(observations); pending=list(engine.pending.values())
                            price_ax.clear(); forecast_chart(price_ax,actual,scored,pending,minutes=max(15,cfg.horizon)); info_box(price_ax,row,experts,method,cfg.horizon); price_fig.tight_layout(); price_fig.canvas.draw_idle(); price_fig.canvas.flush_events()
                            if fig is not None:
                                draw(fig,axes,scored,row,total,sums,len(pending),frame=actual.drop(columns=['ChartPrice','ChartTimestamp','ChartProvider'],errors='ignore'),pending_rows=pending)
                                info_box(axes.ravel()[0],row,experts,method,cfg.horizon)
                            # Avoid expensive image writes on every five-second iteration.
                            if count-initial==1 or (count-initial)%12==0:
                                price_fig.savefig(run.path/'live_forecast.png',dpi=150)
                                if fig is not None: fig.savefig(run.path/'live_dashboard.png',dpi=120)
                        except Exception as e:
                            run.logger.warning("Live visualization update failed: %s", e, exc_info=True)
                    if limit and count-initial>=limit: break
            except (ValueError,KeyError,requests.RequestException) as e:
                run.logger.warning('Live observation skipped: %s',e)
            delay=max(.01,poll-(time.monotonic()-tick))
            if plot:
                try: plt.pause(delay)
                except Exception as e:
                    run.logger.warning("Live GUI event failed: %s", e, exc_info=True)
                    time.sleep(delay)
            else: time.sleep(delay)
    except KeyboardInterrupt:
        run.logger.info('Live session stopped by user')
    finally:
        checkpoint(); session.close()
        if plot:
            try:
                price_fig.savefig(run.path/'live_forecast.png',dpi=150)
                if fig is not None and plt.fignum_exists(fig.number):
                    fig.savefig(run.path/'live_dashboard.png',dpi=120)
            except Exception as e:
                run.logger.warning('Final visualization save failed: %s', e, exc_info=True)
            finally:
                if fig is not None: plt.close(fig)
                plt.close(price_fig)
