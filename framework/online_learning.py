"""Closed-candle adaptive sessions; original artifacts are read-only."""
from framework.device import device_call, device_scope, on_device, model_inputs
from framework.forecast_context import latest, warmup, valid_ends, windows
import json,time,shutil
import numpy as np
import requests
import pandas as pd
from pathlib import Path
from framework.live import candles,make_features,reconstruct,forecast_chart,draw,ask_analytics,ask_price_api,load_price_apis,fetch_chart_price
from framework.registry import read,digest
from framework.data_loader import load_data,COLUMNS
from framework.dataset import scale_targets
from framework.online_scheduler import DEFAULTS as LR_DEFAULTS, options, validate, initial, observe, advance, reinforcement_advance


def objective_metadata(experts, method, scope, fusion_loss="mse"):
    """Record objectives separately from recovery identity/settings."""
    return dict(experts=[dict(id=e.id, loss=getattr(e.cfg, 'loss', 'mse'),
                              adaptive=scope in ('experts', 'both')) for e in experts],
                fusion=dict(loss=fusion_loss, adaptive=scope in ('fusion', 'both')) if method=='learned' else None)


def samples(frame,e):
    f=make_features(frame,e.cfg.feature_set)
    if list(f.columns)!=e.meta['features']: raise ValueError('Feature order mismatch')
    x=((f.to_numpy()-e.meta['center'])/np.asarray(e.meta['scale'])).astype('float32')
    h=e.cfg.horizon; c=frame.Close.to_numpy(); a,b=c[:-h],c[h:]
    y={'absolute':lambda:b,'difference':lambda:b-a,'return':lambda:b/a-1,'log_return':lambda:np.log(b/a)}[e.cfg.target]()
    if 'volume_scale' in e.scale:
        y=np.column_stack((y,frame.Volume.to_numpy()[h:]))
    y=scale_targets(y,e.scale)
    valid=valid_ends(x[:-h],e.cfg)&(np.isfinite(y).all(axis=1) if y.ndim==2 else np.isfinite(y))
    return x,windows(x,np.flatnonzero(valid),e.cfg),y[valid],(frame.Timestamp.to_numpy()[h:]+60)[valid]


CANDLE_GRACE_SECONDS = 5
POLL_SECONDS = 5

def completed_cutoff(now, grace=CANDLE_GRACE_SECONDS):
    return (int(now-grace)//60-1)*60

def numeric_metrics(value):
    if isinstance(value,dict): return {k:numeric_metrics(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [numeric_metrics(v) for v in value]
    if hasattr(value,'numpy'): value=value.numpy()
    if isinstance(value,(np.ndarray,np.generic)): return value.tolist()
    return value


def extend(frame,cutoff,fetcher=candles, *, attempts=1, logger=None, sleep=time.sleep):
    chunks=[frame[COLUMNS]]
    for start in range(int(frame.Timestamp.iloc[-1])+60,cutoff+1,999*60):
        end=min(start+998*60,cutoff)
        expected=np.arange(start,end+1,60)
        for attempt in range(1,attempts+1):
            try:
                chunk=fetcher(start,end)[COLUMNS]
                if not np.array_equal(chunk.Timestamp.to_numpy(),expected):
                    raise ValueError(f'Expected {len(expected)} candles, received {len(chunk)}; timestamps differ')
                if attempt>1 and logger: logger.info("Candle batch %d..%d recovered on attempt %d",start,end,attempt)
                break
            except (ValueError,KeyError,requests.RequestException) as exc:
                if logger: logger.warning('Candle batch %d..%d | expected %d | attempt %d/%d | %s',start,end,len(expected),attempt,attempts,exc)
                if attempt==attempts: raise ValueError(f'Candle batch {start}..{end} failed: {exc}') from exc
                sleep(2**(attempt-1))
        chunks.append(chunk)
    return pd.concat(chunks,ignore_index=True)


def prepare_startup(frame, experts, days, cutoff, fetcher=candles, **retry):
    frame=extend(frame,cutoff,fetcher,**retry).tail(max(d*1440+warmup(e.cfg) for d,e in zip(days,experts))).reset_index(drop=True)
    last=int(frame.Timestamp.iloc[-1])+60
    if last!=cutoff+60: raise ValueError('Startup dataset does not end at requested cutoff')
    for e,d in zip(experts,days):
        _,x,y,t=samples(frame.tail(d*1440+warmup(e.cfg)),e)
        if not len(y) or t[-1]!=last: raise ValueError('Latest completed target is not eligible')
    return frame,last


def commit(run, frame, experts, fusion, state):
    root = run.path / 'online_snapshots'
    root.mkdir(exist_ok=True)

    name = f"{state['last']}_{time.time_ns()}"
    tmp = root / (name + '.tmp')
    tmp.mkdir()

    try:
        frame[COLUMNS].to_csv(
            tmp / 'dataset.csv', index=False
        )

        for i, e in enumerate(experts):
            e.model.save(tmp / f'expert_{i}.keras')

        if fusion is not None:
            fusion.save(tmp / 'fusion.keras')

        (tmp / 'state.json').write_text(
            json.dumps(state, allow_nan=False)
        )

        tmp.rename(root / name)

        run.save('online_latest.json', {
            'generation': name
        })

        # Retain only the latest two committed snapshots.
        snapshots = sorted(
            (
                p for p in root.iterdir()
                if p.is_dir()
                and not p.name.endswith('.tmp')
                and (p / 'state.json').is_file()
            ),
            key=lambda p: int(p.name.rsplit('_', 1)[-1]),
            reverse=True
        )

        for old in snapshots[2:]:
            try:
                shutil.rmtree(old)
            except OSError as exc:
                run.logger.warning(
                    'Snapshot cleanup failed for %s: %s',
                    old.name, exc
                )

    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def choose_scope(method, scope=None, interactive=False):
    if scope is None and method=='learned' and interactive:
        scope={'1':'experts','2':'fusion','3':'both'}.get(input('Adaptation: 1 Experts, 2 Fusion, 3 Both [3]: ').strip() or '3')
        if scope is None: raise ValueError('Invalid adaptation scope')
    if scope is None and method=='learned': raise ValueError('Missing required configuration: online_scope (YAML or --online-scope)')
    scope=scope or 'experts'
    if scope not in ('experts','fusion','both') or (method!='learned' and scope!='experts'): raise ValueError('Invalid adaptation scope')
    return scope


def optimizer_iteration(model):
    opt=getattr(model,'optimizer',None)
    value=getattr(opt,'iterations',None)
    return None if value is None else int(np.asarray(value.numpy() if hasattr(value,'numpy') else value))


def make_incremental_step(model, tf):
    # One persistent graph per mutable model, rather than a new iterator per sample.
    @tf.function(reduce_retracing=True)
    def step(x,y):
        with device_scope('online training'):
            return model.train_step((model_inputs(model, x),y))
    return step


@on_device('online training')
def train_generation(models, fusion, batches, fusion_rows, mode, batch_sizes, logger=None, steps=None):
    """Worker owns all mutable models and optimizer slots. Failure is fatal to this worker."""
    def train(model,x,y,size,label):
        if model is None or not len(y): return
        started=time.monotonic(); before=optimizer_iteration(model)
        if logger: logger.info('%s %s started | samples %d',label,mode,len(y))
        if mode=='incremental':
            for i in range(len(y)):
                loss=steps[id(model)](x[i:i+1],y[i:i+1]) if steps is not None else model.train_on_batch(model_inputs(model, x[i:i+1]),y[i:i+1])
                if logger and (i==0 or (i+1)%10==0 or i+1==len(y)):
                    logger.info('%s step %d/%d | metrics %s',label,i+1,len(y),numeric_metrics(loss))
        else:
            history=model.fit(model_inputs(model, x),y,epochs=1,batch_size=size,shuffle=False,verbose=0)
            if logger: logger.info('%s epoch metrics %s',label,numeric_metrics(getattr(history,'history',None)))
        after=optimizer_iteration(model)
        expected=len(y) if mode=='incremental' else (len(y)+size-1)//size
        if before is not None and after!=before+expected:
            raise ValueError(f'{label} optimizer iterations {before} -> {after}; expected +{expected}')
        if logger: logger.info('%s completed | %.3fs | optimizer iterations %s -> %s | expected steps %d',label,time.monotonic()-started,before,after,expected)
    for i,(model,(x,y),size) in enumerate(zip(models,batches,batch_sizes)):
        train(model,x,y,size,f'Expert {i+1}')
    if fusion is not None and fusion_rows:
        x,y=map(np.asarray,zip(*fusion_rows))
        train(fusion,x,y,32,'Fusion')
    weights=[None if m is None else m.get_weights() for m in models]+[None if fusion is None else fusion.get_weights()]
    if any(not np.isfinite(w).all() for group in weights if group is not None for w in group): raise ValueError('Nonfinite trained weights')
    return weights


BITSTAMP_TICKER = 'https://www.bitstamp.net/api/v2/ticker/btcusd/'


def display_price(session, provider, current):
    _, url, path = provider
    if url == BITSTAMP_TICKER and path == 'last':
        return current
    return fetch_chart_price(session, url, path)



def select_online_snapshot(sources, days, logger):
    snapshots = []
    verified = set()

    for s in sources:
        snapshot = Path(s['path'])
        key = (snapshot.resolve(), s['sha256'])

        if key in verified:
            continue

        if digest(snapshot) != s['sha256']:
            raise ValueError(
                f'Original snapshot hash mismatch: {snapshot}'
            )

        candidate = load_data(snapshot, max(days))[COLUMNS]
        snapshots.append((candidate, snapshot))
        verified.add(key)

    frame, selected_snapshot = max(
        snapshots,
        key=lambda item: (
            int(item[0].Timestamp.iloc[-1]),
            len(item[0]),
            str(item[1])
        )
    )

    logger.info(
        'Online startup snapshot: %s | verified snapshots: %d',
        selected_snapshot, len(snapshots)
    )
    return frame


@on_device('online fusion initialization')
def initialize_online_fusion(experts, horizon, run, loss):
    from tensorflow import keras
    from framework.losses import get_loss

    n = len(experts)
    if n == 0:
        raise ValueError('Online fusion requires experts')

    keras.utils.set_random_seed(42)

    # Initial prediction: horizon-adjusted mean expert return.
    # The neural correction starts at zero.
    inputs = keras.Input(shape=(n,))
    hidden = keras.layers.Dense(16, activation='elu')(inputs)
    correction = keras.layers.Dense(
        1,
        kernel_initializer='zeros',
        bias_initializer='zeros'
    )(hidden)

    import numpy as np

    weights = np.asarray([
        horizon / e.cfg.horizon / n for e in experts
    ], dtype='float32').reshape(n, 1)

    baseline = keras.layers.Dense(
        1,
        use_bias=False,
        trainable=False,
        kernel_initializer=keras.initializers.Constant(weights)
    )(inputs)

    output = keras.layers.Add()([baseline, correction])
    model = keras.Model(inputs, output)

    model.compile(optimizer='adam', loss=get_loss(loss))
    model.optimizer.build(model.trainable_variables)

    run.save('fusion_objective.json', {'loss': loss})
    run.save('fusion_scaling.json', {
        'center': [0.0] * n,
        'scale': [1.0] * n,
        'target_center': 0.0,
        'target_scale': 1.0
    })

    model.save(run.path / 'fusion.keras')

    run.logger.info(
        'Fresh online fusion initialized | experts: %d | loss: %s',
        n, loss
    )
    run.logger.info(
        'Fusion learning uses matured live predictions only'
    )


def run_online(experts,horizon,run,args,method='individual',strategy=None):
    import copy, requests, tensorflow as tf
    from types import SimpleNamespace
    from tensorflow import keras
    from framework.losses import register_losses, choose_fusion_loss, FUSION_LOSS_NAMES
    register_losses()
    from framework.async_training import TrainingWorker
    from framework.live import fetch_developing, append
    from framework.live_ensemble import mean_price,info_box
    from framework.experiment_resolver import resolve
    root=args.experiment_dir; mode=args.online_method; interval=args.online_interval or (1 if mode=='incremental' else 5)
    scope=choose_scope(method,getattr(args,'online_scope',None))
    days=[e.cfg.historical_days or getattr(args,'online_days',None) for e in experts]
    if any(d is None or d<=0 for d in days): raise ValueError('All-history experts require --online-days')
    settings=dict(experts=[e.identity for e in experts],horizon=horizon,method=method,strategy=strategy,online_method=mode,lr=args.online_learning_rate,interval=interval,window=args.calibration_window,minimum=args.calibration_minimum,scope=scope,days=days,version=2)
    policy=options(args); validate(policy)
    settings.update(policy)
    reinforcement=policy['online_lr_scheduler']=='reinforcement'
    if reinforcement:
        cfg=run.cfg
        settings['rl_lr_settings']=dict(factors=cfg.rl_lr_factors,seed=cfg.seed,alpha=cfg.rl_lr_alpha,epsilon=cfg.rl_lr_epsilon)
    rl_settings=getattr(args,"rl_settings",None)
    if rl_settings: settings["rl_settings"]=rl_settings
    poll=run.cfg.live_poll_seconds; grace=run.cfg.candle_grace_seconds
    fusion_loss='mse'
    fusion=None; fs=None; models=[]; train_fusion=None; saved_models=[]; saved_fusion=None
    def load(path,training):
        with device_scope('online model loading'):
            m=keras.models.load_model(path,compile=training)
        if training:
            if m.optimizer is None: raise ValueError('Saved optimizer unavailable')
            m.optimizer.learning_rate.assign(args.online_learning_rate)
        return m
    if args.online_resume:
        old=resolve(root,args.online_resume); folder=old/'online_snapshots'/read(old/'online_latest.json')['generation']; state=read(folder/'state.json')
        if reinforcement: settings['rl_lr_settings']=state['settings']['rl_lr_settings']
        if {**LR_DEFAULTS, **state['settings']}!=settings: raise ValueError('Recovery settings mismatch')
        state['settings']=settings
        poll=state.get('live_poll_seconds',5); grace=state.get('candle_grace_seconds',5)
        if method=='learned':
            fusion_loss=(state.get('objectives', {}).get('fusion') or {}).get('loss', 'mse')
            if fusion_loss not in FUSION_LOSS_NAMES: raise ValueError('Unknown saved fusion loss')
            run.save('fusion_objective.json', {'loss': fusion_loss})
        frame=load_data(folder/'dataset.csv',None)[COLUMNS]; fs=state['fs']
    else:
        sources=[read(resolve(root,e.id)/'data_source.json') for e in experts]
        frame = select_online_snapshot(sources, days, run.logger)
        if method=='learned':
            fusion_loss=run.cfg.fusion_loss
            initialize_online_fusion(experts,horizon,run,fusion_loss)
            fs=read(run.path/'fusion_scaling.json')
        last=int(frame.Timestamp.iloc[-1])+60
        state=dict(settings=settings,expert_pending=[],total=0,sums=[0.,0.,0.],last=last,trained=[last]*len(experts),epoch=last,pending=[],native_pending=[],history=[],fusion_rows=[],fusion_trained=0,issued=0,generation=0,fs=fs)
    for i,e in enumerate(experts):
        path=folder/f'expert_{i}.keras' if args.online_resume else resolve(root,e.id)/'model.keras'
        e.model=load(path,False); saved_models.append(load(path,scope in ('experts','both'))); models.append(saved_models[-1] if scope in ('experts','both') else None)
    if method=='learned':
        path=folder/'fusion.keras' if args.online_resume else run.path/'fusion.keras'
        fusion=load(path,False); saved_fusion=load(path,scope in ('fusion','both')); train_fusion=saved_fusion if scope in ('fusion','both') else None
    if not args.online_resume:
        run.logger.info('Preparing fresh online dataset; offline snapshot remains unchanged')
        cutoff=completed_cutoff(time.time(),grace)
        frame,last=prepare_startup(frame,experts,days,cutoff,attempts=4,logger=run.logger)
        state.update(last=last,trained=[last]*len(experts),epoch=last)
        run.logger.info('Online startup prepared | rows %d | training cursor %d',len(frame),last)
    forecast_rl=control_rl=None
    if rl_settings:
        from framework.rl_agent import ForecastPolicy,Agent,bucket
        forecast_rl=ForecastPolicy(count=len(experts) if method!='individual' else 0,**{k:v for k,v in rl_settings.items() if k!='control_gamma'},state=state.get('forecast_rl'))
        control_rl=Agent(3,seed=rl_settings['seed'],alpha=rl_settings['alpha'],epsilon=rl_settings['epsilon'],gamma=rl_settings.get('control_gamma',.95),state=state.get('control_rl'))
        state.setdefault('control_transition',None)
        state.setdefault('control_errors',[])
    objectives=objective_metadata(experts,method,scope,fusion_loss)
    if 'objectives' in state and state['objectives']!=objectives:
        raise ValueError('Recovery objective metadata mismatch')
    state['objectives']=objectives
    run.save('online_objectives.json',objectives)
    run.logger.info('Online objectives | %s',json.dumps(objectives))
    from framework.live import configured_display
    analytics,provider=configured_display(run.cfg,not args.no_live_plot,state.get('chart_provider'),state.get('analytics_dashboard'))
    state.update(live_poll_seconds=poll,candle_grace_seconds=grace,analytics_dashboard=analytics)
    state["chart_provider"] = provider[0]
    run.logger.info("Actual chart price provider: %s (display only)", provider[0])
    adaptive=[*models,train_fusion]
    state.setdefault('lr_states',[initial(args.online_learning_rate) if m is not None else None for m in adaptive])
    state.setdefault('lr_scores',[[0,0.,0.] for m in adaptive])
    if reinforcement: state.setdefault('rl_generation_scores',[{} for m in adaptive])
    def score_lr(i,r,actual):
        observe(state['lr_scores'][i],r['predicted'],actual,r['current'])
        if reinforcement:
            start=state['lr_states'][i].get('rl_start_generation',0) if state['lr_states'][i] is not None else 0
            if state['lr_states'][i] is not None and r['generation']>=start:
                buckets=state['rl_generation_scores'][i]
                observe(buckets.setdefault(str(r['generation']),[0,0.,0.]),r['predicted'],actual,r['current'])
                for key in list(buckets):
                    if int(key)<start: del buckets[key]
    for m,ls in zip(adaptive,state['lr_states']):
        if m is not None: m.optimizer.learning_rate.assign(ls['lr'])
    expert_indices={e.id:i for i,e in enumerate(experts)}
    def iterations(): return [optimizer_iteration(m) for m in adaptive]
    if args.online_resume:
        restored=iterations()
        if 'optimizer_iterations' in state and state['optimizer_iterations']!=restored:
            raise ValueError('Recovery optimizer iteration mismatch')
        run.logger.info('Recovered generation %d | training cursor %s | optimizer iterations %s | checkpoint verification %s',state['generation'],state['trained'],restored,'passed' if 'optimizer_iterations' in state else 'legacy checkpoint, no recorded iterations')
    steps={id(m):make_incremental_step(m,tf) for m in adaptive if m is not None} if mode=='incremental' else None
    def checkpoint(frame,st):
        st['optimizer_iterations']=iterations()
        if forecast_rl and st is state:
            st['forecast_rl']=forecast_rl.agent.dump(); st['control_rl']=control_rl.dump()
        commit(run,frame,[SimpleNamespace(model=m) for m in saved_models],saved_fusion,st)
    run.save('online_config.json',settings); checkpoint(frame,state)
    worker=TrainingWorker(); session=requests.Session(); fig=None; dashboard=axes=None; initial_issued=state['issued']; scored=[]; observations=[]; failed=False; submitted_at=None; deferred_candle=False; missed_cycles=0
    if not args.no_live_plot:
        import matplotlib.pyplot as plt
        exp_name = getattr(run, 'exp_name', None) or getattr(run, 'id', 'Unnamed')
        short_id = getattr(run, 'id', '').rsplit('_', 1)[-1]
        prefix = 'Live RL' if rl_settings else 'Live'
        kind = 'Online Price Forecast' if method == 'individual' else 'Online Ensemble Price Forecast'
        title = f"{prefix} {kind} | {method.title()} | {mode.title()} | Scope: {scope.title()} | Exp. Name: {exp_name}"
        if short_id and exp_name != getattr(run, 'id', None):
            title += f" [{short_id}]"
        plt.ion()
        if analytics:
            dashboard,axes=plt.subplots(4,2,num=title+" Analytics",figsize=(14,10))
            dashboard.subplots_adjust(hspace=.65,wspace=.32)
            dashboard.show()
        fig,ax=plt.subplots(num=title,figsize=(12,5))
        fig.show()
        plt.show(block=False)
        fig.canvas.flush_events()
    def fx(prices,current): return ((np.asarray(prices)/current-1-fs['center'])/np.asarray(fs['scale'])).astype('float32')
    def work(batches,rows,snapshot,st):
        started=time.monotonic()
        active=[bool(len(y)) for _,y in batches]+[bool(rows)]
        for i,(m,has_data) in enumerate(zip(adaptive,active)):
            if m is not None and has_data:
                lr=reinforcement_advance(st['lr_states'][i],st['rl_generation_scores'][i],args.online_learning_rate,policy,{**settings['rl_lr_settings'],'seed':settings['rl_lr_settings']['seed']+i},st['generation']) if reinforcement else advance(st['lr_states'][i],st['lr_scores'][i],args.online_learning_rate,policy)
                if control_rl and not reinforcement: lr=min(args.online_learning_rate,lr*st['rl_lr_multiplier'])
                if control_rl and not reinforcement: st['lr_states'][i]['lr']=lr
                m.optimizer.learning_rate.assign(lr)
                run.logger.info('Online LR | model %d | generation %d | %s | %.9g',i,st['generation'],policy['online_lr_scheduler'],lr)
        weights=train_generation(models,train_fusion,batches,rows,mode,[e.cfg.batch_size for e in experts],run.logger,steps)
        run.logger.info('Saving recovery checkpoint for generation %d',st['generation'])
        checkpoint(snapshot,st)
        run.logger.info('Recovery checkpoint saved for generation %d',st['generation'])
        return weights,st,time.monotonic()-started
    try:
        while True:
            tick=time.monotonic()
            if fig is not None and not plt.fignum_exists(fig.number): break
            if dashboard is not None and not plt.fignum_exists(dashboard.number): dashboard=axes=None
            try: result=worker.poll()
            except Exception:
                failed=True; run.logger.exception('Training failed; serving last committed generation; restart to recover optimizer state'); result=None
            if result is not None:
                weights,st,duration=result
                # Main thread alone publishes; no inference occurs during this swap.
                for m,w in zip([e.model for e in experts]+[fusion],weights):
                    if w is not None: m.set_weights(w)
                for k in ('trained','epoch','generation','fusion_trained','lr_states'): state[k]=st[k]
                if control_rl and not reinforcement: state['control_transition']=st['control_transition']
                run.logger.info('Published generation %d | training/checkpoint %.3fs | submission-to-publication %.3fs',state['generation'],duration,time.monotonic()-submitted_at)
            issued_before=state['issued']
            try:
                cutoff=completed_cutoff(time.time(),grace)
                if cutoff>int(frame.Timestamp.iloc[-1]):
                    try:
                        updated=extend(frame,cutoff)
                    except (ValueError,requests.RequestException) as exc:
                        deferred_candle=True
                        age=time.time()-(cutoff+60)
                        log=run.logger.info if age<15 else run.logger.warning
                        log('Completed candle deferred | cutoff %d | age %.1fs | %s',cutoff,age,exc)
                        updated=None
                    if updated is not None and deferred_candle:
                        run.logger.info('Completed candle acquisition recovered | cutoff %d',cutoff)
                        deferred_candle=False
                else:
                    updated=None
                if updated is not None:
                    # Mature recorded closed-candle fusion observations.
                    closes=dict(zip(updated.Timestamp+60,updated.Close))
                    remaining=[]
                    for r in state['native_pending']:
                        if r['target_utc']>cutoff+60: remaining.append(r); continue
                        if r['target_utc'] in closes:
                            a=float(closes[r['target_utc']]); state['fusion_rows'].append([r['target_utc'],fx(r['prices'],r['current']).tolist(),(a/r['current']-1-fs['target_center'])/fs['target_scale']])
                    state['native_pending']=remaining
                    state['last']=cutoff+60
                    frame=updated.tail(max(d*1440+warmup(e.cfg) for d,e in zip(days,experts))).reset_index(drop=True)
                    state['fusion_rows']=[r for r in state['fusion_rows'] if r[0]>state['last']-max(days)*86400]
                    if fusion is not None and scope in ('fusion','both') and time.time()<state['last']+60:
                        # Separate closed-candle training forecast; never backfill missed issues.
                        cp=float(frame.Close.iloc[-1]); pp=[]
                        for e in experts:
                            f=make_features(frame.tail(warmup(e.cfg)),e.cfg.feature_set)
                            x=latest(f,e.cfg,e.meta).astype('float32')
                            raw=float(np.asarray(device_call('online inference', e.model, model_inputs(e.model, x[None,:]),training=False)).reshape(-1)[0])
                            pp.append(float(reconstruct(cp,raw*e.scale['scale']+e.scale['center'],e.cfg.target)))
                        if np.isfinite(pp).all() and min(pp)>0:
                            state['native_pending'].append(dict(target_utc=state['last']+60*horizon,current=cp,prices=pp))
                if not failed and worker.job is None and state['last']-state['epoch']>=interval*60:
                    st=copy.deepcopy(state); batches=[]
                    for i,e in enumerate(experts):
                        _,x,y,t=samples(frame.tail(days[i]*1440+warmup(e.cfg)),e)
                        mask=(t>state['trained'][i]) if mode=='incremental' else (t>state['last']-days[i]*86400+60*e.cfg.horizon)
                        batches.append((x[mask],y[mask])); st['trained'][i]=int(t[-1]) if len(t) else state['trained'][i]
                    rows=[(r[1],r[2]) for r in state['fusion_rows'] if mode=='epoch' or r[0]>state['fusion_trained']]
                    if state['fusion_rows']: st['fusion_trained']=state['fusion_rows'][-1][0]
                    st['epoch']=state['last']; st['generation']+=1
                    if any(m is not None and len(y) for m,(_,y) in zip(models,batches)) or (train_fusion is not None and rows):
                        run.logger.info('Submitting generation %d | expert samples %s | fusion samples %d',st['generation'],[len(y) if m is not None else 0 for m,(_,y) in zip(models,batches)],len(rows) if train_fusion is not None else 0)
                        if control_rl and not reinforcement:
                            errors=state['control_errors']; context=str(bucket(float(np.mean(errors)) if errors else 0.,rl_settings.get('threshold',.001)))
                            action=control_rl.choose(context)
                            state['control_errors']=[]
                            st['rl_lr_multiplier']=[1.,.5,.25][action]
                            run.logger.info('RL control | generation %d | action %d | LR multiplier %.2f | updates %d',st['generation'],action,st['rl_lr_multiplier'],control_rl.updates)
                            st['control_transition']=[context,action]; st['control_errors']=[]
                            st['forecast_rl']=copy.deepcopy(forecast_rl.agent.dump()); st['control_rl']=copy.deepcopy(control_rl.dump())
                        submitted_at=time.monotonic()
                        worker.submit(work,batches,rows,frame.copy(),st)
                live=fetch_developing(session,max(warmup(e.cfg) for e in experts)) if any(warmup(e.cfg)>300 for e in experts) else fetch_developing(session)
                response=session.get(BITSTAMP_TICKER,timeout=8); response.raise_for_status()
                # Bitstamp ticker serves inference and scoring.
                current=float(response.json()['last']); issue=int(time.time())
                if not np.isfinite(current) or current<=0 or int(live.Timestamp.iloc[-1])!=issue//60*60: raise ValueError('Invalid developing observation')
                i=live.index[-1]; live.loc[i,'Close']=current; live.loc[i,'High']=max(live.loc[i,'High'],current); live.loc[i,'Low']=min(live.loc[i,'Low'],current)
                remaining=[]
                for r in state['pending']:
                    if r['target_utc']>issue: remaining.append(r); continue
                    if issue-r['target_utc']<=10:
                        if forecast_rl:
                            forecast_rl.mature(r,current,logger=run.logger)
                            error=abs(r['rl_baseline']-current)/r['current']
                            state['control_errors']=(state['control_errors']+[error])[-300:]
                            if not reinforcement and r.get('rl_control') is not None:
                                context,action=r['rl_control']; control_rl.update(context,action,-error*1000,str(bucket(error,rl_settings.get('threshold',.001))))
                                run.logger.info('RL control reward | action %d | reward %+.6f | cumulative reward %+.6f (since update %d) | updates %d',action,-error*1000,control_rl.cumulative_reward,control_rl.reward_start_update,control_rl.updates)
                        r=dict(r,actual=current,actual_utc=issue); score_lr(-1,dict(r,predicted=r.get('rl_baseline',r['predicted'])) if reinforcement else r,current) if train_fusion is not None else None; scored.append(r); state['total']+=1; state['sums']=[v+abs(r[k]-current) for v,k in zip(state['sums'],('predicted','bias_corrected','persistence'))]; append(run.path/'live_scores.csv',r); state['history']=(state['history']+[current-r['predicted']])[-args.calibration_window:]
                state['pending']=remaining
                remaining=[]
                for r in state['expert_pending']:
                    if r['target_utc']>issue: remaining.append(r); continue
                    if issue-r['target_utc']<=10:
                        score_lr(expert_indices[r['model_id']],r,current)
                        append(run.path/'expert_scores.csv',dict(r,actual=current,actual_utc=issue))
                state['expert_pending']=remaining
                prices=[]; max_feature=0.
                for e in experts:
                    f=make_features(live.tail(warmup(e.cfg)),e.cfg.feature_set)
                    if list(f.columns)!=e.meta['features']: raise ValueError('Feature mismatch')
                    x=latest(f,e.cfg,e.meta).astype('float32')
                    if not np.isfinite(x).all(): raise ValueError('Invalid features')
                    max_feature=max(max_feature,float(np.max(np.abs(x))))
                    raw=float(np.asarray(device_call('online inference', e.model, model_inputs(e.model, x[None,:]),training=False)).reshape(-1)[0]); prices.append(float(reconstruct(current,raw*e.scale['scale']+e.scale['center'],e.cfg.target)))
                p=prices[0] if method=='individual' else mean_price(prices,[e.cfg.horizon for e in experts],horizon,current) if method=='mean' else current*(1+float(np.asarray(device_call('online inference', fusion, model_inputs(fusion, fx(prices,current)[None,:]),training=False)).reshape(-1)[0])*fs['target_scale']+fs['target_center'])
                if not np.isfinite([p,*prices]).all() or min(p,*prices)<=0: raise ValueError('Invalid prediction')
                correction=float(np.mean(state['history'])) if len(state['history'])>=args.calibration_minimum else 0.
                row=dict(issue_utc=issue,target_utc=issue+60*horizon,current=current,predicted=p,persistence=current,bias_corrected=max(p+correction,1e-6),affine_corrected=p,expert_prices=json.dumps(prices),generation=state['generation'])
                if forecast_rl:
                    forecast_rl.issue(row,prices if method!='individual' else (),[e.cfg.horizon for e in experts] if method!='individual' else (),horizon,logger=run.logger)
                    row['rl_control']=state['control_transition']
                if time.time()<row['target_utc']:
                    state['pending'].append(row); state['issued']+=1; append(run.path/'live_forecasts.csv',row)
                    for e,v in zip(experts,prices): state['expert_pending'].append(dict(model_id=e.id,issue_utc=issue,target_utc=issue+60*e.cfg.horizon,current=current,predicted=v,generation=state['generation']))
                    run.save('live_summary.json',dict(issued=state['issued'],matured=state['total'],generation=state['generation'],mae=dict(zip(('predicted','bias_corrected','persistence'),[v/state['total'] for v in state['sums']])) if state['total'] else None))
                    chart_price = float('nan')
                    if fig is not None:
                        try:
                            chart_price = display_price(session, provider, current)
                        except (ValueError, KeyError, IndexError, TypeError, requests.RequestException) as exc:
                            run.logger.warning('%s chart observation unavailable: %s', provider[0], exc)
                        chart_time = int(time.time())
                        observations.append(dict(Timestamp=issue-60,Close=current,ChartPrice=chart_price,ChartTimestamp=chart_time,ChartProvider=provider[0]))
                        append(run.path/'live_chart_observations.csv',dict(observed_utc=chart_time,price=chart_price,provider=provider[0]))
                        observations=observations[-300:]
                    if fig is not None:
                        ax.clear(); forecast_chart(ax,pd.DataFrame(observations),scored[-300:],state['pending'],minutes=max(15,horizon))
                        if method!='individual': info_box(ax,row,experts,method,horizon)
                        fig.tight_layout()
                        fig.canvas.draw_idle()
                        fig.canvas.flush_events()
                        if dashboard is not None:
                            try:
                                # Display-only metadata; preserve existing CSV and checkpoint schemas.
                                def diagnostic(r):
                                    return dict(r,bias_correction_usd=r['bias_corrected']-r['predicted'],poll_seconds=poll,max_abs_normalized_feature=r.get('max_abs_normalized_feature',float('nan')))
                                raw,bias,persist=state['sums']
                                draw(dashboard,axes,[diagnostic(r) for r in scored[-300:]],diagnostic(dict(row,max_abs_normalized_feature=max_feature)),state['total'],np.array([raw,bias,raw,persist]),len(state['pending']),frame=pd.DataFrame(observations).drop(columns=['ChartPrice','ChartTimestamp','ChartProvider'],errors='ignore'),pending_rows=[diagnostic(r) for r in state['pending']])
                            except Exception:
                                run.logger.warning('Online analytics update failed',exc_info=True)
                run.logger.info('Generation %d | inference cycle %.3fs | training active %s',state['generation'],time.monotonic()-tick,worker.job is not None)
                if args.live_limit and state['issued']-initial_issued>=args.live_limit: break
            except (ValueError,KeyError,requests.RequestException) as exc: run.logger.warning('Observation deferred: %s',exc)
            elapsed=time.monotonic()-tick
            if state['issued']==issued_before:
                missed_cycles+=1
                run.logger.info('Inference cycle without forecast | total %d',missed_cycles)
            if elapsed>poll: run.logger.warning('Inference deadline missed: %.3fs',elapsed)
            if fig is not None: plt.pause(max(.01,poll-elapsed))
            else: time.sleep(max(.01,poll-elapsed))
    except KeyboardInterrupt: run.logger.info('Stopping online session')
    finally:
        run.logger.info('Session inference cycles without forecast: %d',missed_cycles)
        worker.close(); session.close()
        if not failed:
            try: result=worker.poll()
            except Exception:
                run.logger.exception('Final training failed; previous checkpoint retained'); result=None; failed=True
            if result is not None:
                _,st,_=result
                for k in ('trained','epoch','generation','fusion_trained','lr_states'): state[k]=st[k]
                if control_rl and not reinforcement: state['control_transition']=st['control_transition']
            if not failed: checkpoint(frame,state)
        if dashboard is not None:
            try: dashboard.savefig(run.path/'live_dashboard.png',dpi=120)
            except Exception: run.logger.warning('Online analytics save failed',exc_info=True)
            finally: plt.close(dashboard)
        if fig is not None: plt.close(fig)
