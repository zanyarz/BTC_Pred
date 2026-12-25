"""Completed-candle live inference. No orders or model updates."""
from framework.device import device_call, device_scope, on_device, model_inputs
import csv
from pathlib import Path
from urllib.parse import urlparse
import sys
import requests
import time
from collections import deque
import numpy as np
import pandas as pd
from framework.features import make_features
from framework.forecast_context import latest, warmup
from framework.dataset import reconstruct
from framework.data_updater import fetch
from framework.data_loader import COLUMNS
from framework.registry import read


def candles(start,end,fetcher=fetch):
    f=pd.DataFrame(fetcher(start,end)).rename(columns={c.lower():c for c in COLUMNS})[COLUMNS].apply(pd.to_numeric,errors='raise')
    f=f[f.Timestamp.between(start,end)].sort_values('Timestamp').reset_index(drop=True)
    if not np.array_equal(f.Timestamp.to_numpy(),np.arange(start,end+1,60)) or not np.isfinite(f.to_numpy()).all() or (f[COLUMNS[1:5]]<=0).any().any() or (f.Volume<0).any() or (f.High<f[['Open','Low','Close']].max(axis=1)).any() or (f.Low>f[['Open','High','Close']].min(axis=1)).any():
        raise ValueError('Invalid or incomplete candle batch')
    return f

class Engine:
    def __init__(self,model,cfg,meta,scaling,window=60,minimum=12):
        self.model=model; self.cfg=cfg; self.meta=meta; self.scaling=scaling
        self.history=deque(maxlen=window); self.minimum=minimum; self.pending={}; self.last=0
    def mature(self,frame):
        prices=dict(zip(frame.Timestamp+60,frame.Close)); rows=[]
        for t in sorted(self.pending):
            if t not in prices: continue
            r=self.pending[t]; a=float(prices[t]); r={**r,'actual':a}
            self.history.append((r['predicted']/r['current']-1,a/r['current']-1)); rows.append(r)
            del self.pending[t]
        return rows
    def predict(self,frame,issue=None):
        rolling=issue is not None
        issue=int(frame.Timestamp.iloc[-1])+60 if issue is None else issue
        if issue<=self.last: return None
        inference_start=time.time()
        f=make_features(frame,self.cfg.feature_set)
        if list(f.columns)!=self.meta['features']: raise ValueError('Feature mismatch')
        x=latest(f,self.cfg,self.meta)
        if not np.isfinite(x).all(): raise ValueError('Invalid live features')
        c=float(frame.Close.iloc[-1])
        model_start=time.time()
        raw_output=float(np.asarray(device_call('forecast inference', self.model, model_inputs(self.model, x.astype('float32')[None,:]), training=False)).reshape(-1)[0])
        model_end=time.time()
        y=raw_output*self.scaling['scale'] + self.scaling['center']
        p=float(reconstruct(c,y,self.cfg.target))
        if not np.isfinite(p) or p<=0: raise ValueError('Invalid prediction')
        inference_end=time.time()
        target=issue+60*self.cfg.horizon
        print("\n========== INFERENCE DEBUG ==========")
        print(f"Observation UTC:   {pd.Timestamp(issue, unit='s', tz='UTC')}")
        print(f"Inference start:   {pd.Timestamp(inference_start, unit='s', tz='UTC')}")
        print(f"Inference finish:  {pd.Timestamp(inference_end, unit='s', tz='UTC')}")
        print(f"Target UTC:        {pd.Timestamp(target, unit='s', tz='UTC')}")
        print(f"Candle age:        {inference_start-issue:.3f} s")
        print(f"Inference time:    {inference_end-inference_start:.3f} s")
        print(f"Model call time:   {model_end-model_start:.3f} s")
        print(f"Time to target:    {target-inference_end:.3f} s")
        print(f"Current price:     {c:.8f}")
        print(f"Raw model output:  {raw_output:.12g}")
        print(f"Target center:     {self.scaling['center']:.12g}")
        print(f"Target scale:      {self.scaling['scale']:.12g}")
        print(f"Unscaled output:   {y:.12g}")
        print(f"Predicted price:   {p:.8f}")
        print(f"Persistence:       {c:.8f}")
        print(f"Difference:        {p-c:+.8f}")
        print(f"Predicted return:  {(p/c-1)*100:+.10f}%")
        if inference_end>=target:
            print("WARNING: Target deadline already passed at inference finish.")
        print("=====================================\n", flush=True)
        bias=intercept=0.; alpha=1.; r=p/c-1
        correction=0.0
        if rolling and len(self.history)>=self.minimum:
            correction=float(np.mean(self.history))
            bias=correction/c
        if not rolling and len(self.history)>=self.minimum:
            a,b=np.asarray(self.history).T; bias=float(np.mean(b-a)); ac=a-a.mean(); bc=b-b.mean()
            alpha=float(np.clip(np.mean(ac*bc)/(np.mean(ac*ac)+.1*np.var(b)+1e-16),0,2)); intercept=float(b.mean()-alpha*a.mean())
        row=dict(issue_utc=issue,target_utc=issue+60*self.cfg.horizon,current=c,predicted=p,persistence=c,bias_corrected=max(p+correction,1e-6) if rolling else c*(1+max(r+bias,-.999999)),affine_corrected=p if rolling else c*(1+max(alpha*r+intercept,-.999999)),alpha=alpha,bias_return=bias,intercept=intercept,matured_count=len(self.history),max_abs_normalized_feature=float(np.max(np.abs(x))))
        if rolling: row['bias_correction_usd']=correction
        self.pending[row['target_utc']]=row; self.last=issue; return row

def append(path,row):
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if f.tell()==0: w.writeheader()
        w.writerow(row); f.flush()

def snapshot(engine, scored, count, total, sums, identity):
    return dict(version=1,identity=identity,last=engine.last,pending=list(engine.pending.values()),history=list(engine.history),recent=list(scored),issued=count,matured=total,sums=sums.tolist())

def restore(engine,state,identity):
    if state['version']!=1 or state['identity']!=identity: raise ValueError('Incompatible live checkpoint')
    engine.last=int(state['last']); engine.pending={r['target_utc']:r for r in state['pending']}; engine.history.extend(state['history'])
    return deque(state['recent'],maxlen=300),int(state['issued']),int(state['matured']),np.asarray(state['sums'],dtype=float)

def diagnostics(scored):
    f=pd.DataFrame(scored); result={}
    if not len(f): return result
    a=f.actual/f.current-1
    for k in ('predicted','bias_corrected','affine_corrected','persistence'):
        p=f[k]/f.current-1
        result[k]=dict(direction_accuracy=float((np.sign(a)==np.sign(p)).mean()),return_correlation=float(a.corr(p)) if len(f)>1 and a.std()>0 and p.std()>0 else None,amplitude_ratio=float(p.std()/a.std()) if len(f)>1 and a.std()>0 else None)
    return result

def lead_lag(scored):
    f=pd.DataFrame(scored)
    if len(f)<3: return {}
    # Exact timestamp joins avoid treating outages as adjacent minutes.
    a=pd.Series((f.actual/f.current-1).to_numpy(),index=f.issue_utc)
    result={}
    for k in ('predicted','bias_corrected','affine_corrected'):
        p=pd.Series((f[k]/f.current-1).to_numpy(),index=f.issue_utc)
        result[k]={}
        for lag in range(-10,11):
            q=a.reindex(p.index+60*lag).to_numpy(); v=p.to_numpy(); ok=np.isfinite(q)&np.isfinite(v)
            result[k][str(lag)]=float(np.corrcoef(v[ok],q[ok])[0,1]) if ok.sum()>=3 and np.std(v[ok])>0 and np.std(q[ok])>0 else None
    return result

def ask_analytics(plot):
    """Only opt in to the analytics figure in an interactive terminal."""
    if not plot or not sys.stdin.isatty():
        return False
    try:
        return input('Show analytics dashboard alongside the forecast window? [y/N]: ').strip().lower() in ('y', 'yes')
    except EOFError:
        return False


def configured_display(cfg, plot, previous=None, previous_analytics=None):
    providers=load_price_apis()
    name=previous or getattr(cfg,'live_price_provider','Coinbase')
    provider=next((p for p in providers if p[0].casefold()==name.casefold()),None)
    if provider is None: raise ValueError(f'Unknown live_price_provider: {name}')
    return bool(plot and (getattr(cfg,'analytics_dashboard',False) if previous_analytics is None else previous_analytics)), provider


def load_price_apis(path=None):
    path = Path(path) if path is not None else Path(__file__).resolve().parent.parent / 'btc_price_apis.txt'
    lines = [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not lines or len(lines) % 3:
        raise ValueError('Expected provider name, HTTPS URL and JSON path triples in btc_price_apis.txt')
    providers = list(zip(lines[::3], lines[1::3], lines[2::3]))
    if len({name.casefold() for name, _, _ in providers}) != len(providers):
        raise ValueError('Duplicate price provider names')
    if any(urlparse(url).scheme != 'https' or not urlparse(url).hostname for _, url, _ in providers):
        raise ValueError('Price provider URLs must use HTTPS')
    if any(not all(path.split('.')) for _, _, path in providers):
        raise ValueError('Invalid JSON price path')
    return providers


def ask_price_api(providers, plot=True, previous=None):
    default = providers[0]
    if previous is not None:
        default = next((p for p in providers if p[0] == previous), default)
    if not plot or not sys.stdin.isatty():
        return default
    print(f'Note that the default BTC price API is {default[0]}.')
    try:
        if input('Would you like to see a list of servers you can fetch BTC data from for actual price during the live session? [y/N]: ').strip().lower() not in ('y', 'yes'):
            return default
        for i, (name, _, _) in enumerate(providers, 1):
            print(f'{i}. {name}' + (' (default)' if name == default[0] else ''))
        while True:
            choice = input(f'Select price provider [{providers.index(default)+1}]: ').strip()
            if not choice:
                return default
            if choice.isdecimal() and 1 <= int(choice) <= len(providers):
                return providers[int(choice)-1]
            print('Invalid selection; please try again.')
    except EOFError:
        return default


def extract_chart_price(data, path):
    """Resolve dotted JSON keys, array indices and single-entry wildcards."""
    value = data
    for part in path.split('.'):
        if isinstance(value, dict):
            if part == '*':
                if len(value) != 1:
                    raise ValueError('JSON wildcard requires exactly one entry')
                value = next(iter(value.values()))
            else:
                value = value[part]
        elif isinstance(value, list) and part.isascii() and part.isdecimal():
            value = value[int(part)]
        else:
            raise ValueError('Invalid JSON price path')
    if isinstance(value, bool):
        raise ValueError('Invalid chart spot price')
    price = float(value)
    if not np.isfinite(price) or price <= 0:
        raise ValueError('Invalid chart spot price')
    return price


def fetch_chart_price(session, url, path):
    response = session.get(url, timeout=2)
    response.raise_for_status()
    return extract_chart_price(response.json(), path)


def run_live_completed(model,cfg,meta,scaling,run,window,minimum,poll=5,plot=True,limit=0,identity=None,recovery=None,previous=None):
    engine=Engine(model,cfg,meta,scaling,window,minimum); scored=deque(maxlen=300); count=0; sums=np.zeros(4); total=0
    if recovery: scored,count,total,sums=restore(engine,recovery,identity)
    initial=count
    analytics = ask_analytics(plot)
    fig = axes = None
    run.save('live_config.json',dict(window=window,minimum=minimum,poll=poll,source='Bitstamp BTC/USD',warmup_candles=warmup(cfg),plot=plot,analytics=analytics,limit=limit,previous_session=previous))
    def checkpoint():
        run.save('live_state.json',snapshot(engine,scored,count,total,sums,identity))
        run.save('live_summary.json',dict(issued=count,matured=total,pending=len(engine.pending),mae=dict(zip(('raw','bias','affine','persistence'),(sums/total).tolist())) if total else None,recent_diagnostics=diagnostics(scored),lead_lag=lead_lag(scored)))
    checkpoint()
    if plot:
        import matplotlib.pyplot as plt
        plt.ion()
        if analytics:
            fig,axes=plt.subplots(4,2,figsize=(14,10)); fig.subplots_adjust(left=.08,right=.97,bottom=.08,top=.92,hspace=.65,wspace=.32); fig.show()
        price_fig,price_ax=plt.subplots(num=f"Live price forecast - Exp. Name: {getattr(run, 'exp_name', None) or getattr(run, 'id', 'Unnamed')}",figsize=(12,5)); price_fig.show()
    frame=None
    try:
        while True:
            if plot and not plt.fignum_exists(price_fig.number): break
            if fig is not None and not plt.fignum_exists(fig.number):
                fig = axes = None
            end=(int(time.time())//60-1)*60
            try:
                start=end-(warmup(cfg)-1)*60 if frame is None else int(frame.Timestamp.iloc[-1])+60
                if engine.pending and min(engine.pending)-60<=end: start=min(start,min(engine.pending)-60)
                if start<=end:
                    # Recover exact target candles in bounded batches; never issue retrospective forecasts.
                    base=frame if frame is not None else pd.DataFrame()
                    chunks=[candles(s,min(s+998*60,end)) for s in range(start,end+1,999*60)]
                    fresh=pd.concat([base]+chunks,ignore_index=True).drop_duplicates('Timestamp',keep='last').sort_values('Timestamp')
                    for row in engine.mature(fresh):
                        scored.append(row); total+=1
                        sums+=np.abs(np.array([row[k] for k in ('predicted','bias_corrected','affine_corrected','persistence')])-row['actual'])
                        append(run.path/'live_scores.csv',row)
                    frame=fresh.tail(warmup(cfg)).reset_index(drop=True)
                    checkpoint()
                    row=engine.predict(frame)
                    if row:
                        count+=1; checkpoint(); append(run.path/'live_forecasts.csv',row)
                        run.logger.info('Live forecast %s | current %.2f raw %.2f affine %.2f | matured %d',row['issue_utc'],row['current'],row['predicted'],row['affine_corrected'],total)
                        if plot:
                            try:
                                pending_rows=list(engine.pending.values())
                                if fig is not None:
                                    draw(fig,axes,scored,row,total,sums,len(engine.pending),frame=frame,pending_rows=pending_rows)
                                price_ax.clear(); forecast_chart(price_ax,frame,scored,pending_rows,minutes=15)
                                price_fig.tight_layout(); price_fig.canvas.draw_idle()
                                price_fig.savefig(run.path/'live_forecast.png',dpi=150)
                                if fig is not None: fig.savefig(run.path/'live_dashboard.png',dpi=120)
                            except Exception as e:
                                run.logger.warning("Live visualization update failed: %s", e, exc_info=True)
                        if limit and count-initial>=limit: break
            except (ValueError,KeyError,requests.RequestException) as e:
                run.logger.warning('Live batch skipped: %s',e)
            if plot:
                try: plt.pause(poll)
                except Exception as e:
                    run.logger.warning("Live GUI event failed: %s", e, exc_info=True)
                    time.sleep(poll)
            else: time.sleep(poll)
    finally:
        checkpoint()
        if plot:
            if fig is not None: plt.close(fig)
            plt.close(price_fig)

def chart_times(values):
    """Convert Unix seconds via bounded Python datetime conversion, preserving NaT."""
    from datetime import datetime, timezone
    result = []
    for value in values:
        try:
            seconds = float(value)
            if not np.isfinite(seconds) or not 0 <= seconds < 4102444800:
                raise ValueError('Invalid chart timestamp')
            result.append(pd.Timestamp(datetime.fromtimestamp(seconds, tz=timezone.utc)))
        except (TypeError, ValueError, OverflowError, OSError):
            result.append(pd.NaT)
    return pd.Series(pd.to_datetime(result, utc=True), index=values.index)


def forecast_chart(ax, frame, scored, pending_rows, minutes=15):
    """Actual candle close times and immutable forecast target times."""
    import matplotlib.dates as mdates
    from matplotlib.ticker import MultipleLocator, StrMethodFormatter
    display = 'ChartPrice' in frame.columns
    legacy = 'Coinbase' in frame.columns and not display
    actual_t = chart_times(frame.ChartTimestamp if display else frame.CoinbaseTimestamp if legacy else frame.Timestamp + 60)
    if display or legacy:
        actual_t = actual_t.fillna(chart_times(frame.Timestamp + 60))
    valid = actual_t.dropna()
    if valid.empty: raise ValueError("No valid chart timestamps")
    now = valid.iloc[-1]
    start = now - pd.Timedelta(minutes=minutes)
    visible = actual_t >= start
    provider = str(frame.ChartProvider.iloc[-1]) if display else 'Coinbase' if legacy else 'Bitstamp'
    actual_prices = pd.to_numeric(frame.ChartPrice if display else frame.Coinbase if legacy else frame.Close, errors='coerce')
    latest_actual = actual_prices.iloc[-1]
    actual_label = f'${latest_actual:,.2f}' if np.isfinite(latest_actual) else 'Unavailable'
    ax.plot(actual_t[visible], actual_prices[visible], label=f'Actual Price: {actual_label} ({provider})', color='black', linewidth=1.6)
    end = now
    rows = sorted({r['target_utc']: r for r in [*scored, *pending_rows]}.values(), key=lambda r:r['target_utc'])
    if rows:
        f = pd.DataFrame(rows)
        f = f[f.target_utc >= start.timestamp()]
        t = chart_times(f.target_utc)
        latest_prediction = f['predicted'].iloc[-1] if not f.empty else np.nan
        prediction_label = f'${latest_prediction:,.2f}' if np.isfinite(latest_prediction) else 'Unavailable'
        ax.plot(t, f['predicted'], label=f'Prediction Price: {prediction_label}', color='tab:blue', linewidth=1.8)
        future = t > now
        if 'bias_corrected' in f:
            latest_calibrated = f['bias_corrected'].iloc[-1] if not f.empty else np.nan
            calibrated_label = f'${latest_calibrated:,.2f}' if np.isfinite(latest_calibrated) else 'Unavailable'
            ax.plot(t, f['bias_corrected'], label=f'Calibrated Price: {calibrated_label}', color='tab:green', linestyle='--', linewidth=1.5)
            ax.scatter(t[future], f.loc[future,'bias_corrected'], color='tab:green', s=15, zorder=4)
        ax.scatter(t[future], f.loc[future, 'predicted'], color='tab:blue', s=24, zorder=5)
        if future.any():
            last = f.loc[future].iloc[-1]
            ax.annotate(f'Predicted: {last["predicted"]-last["current"]:+.2f} USD (Bitstamp ref.)',
                        (t[future].iloc[-1], last['predicted']), xytext=(5, 12),
                        textcoords='offset points', fontsize=8, color='tab:blue')
        end = max(now, t.max()) if len(t) else now
        if end > now:
            ax.axvspan(now, end, color='gray', alpha=.12)
    ax.axvline(now, color='gray', linestyle=':', label='Latest actual')
    ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1, tz=now.tz))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=now.tz))
    # Keep the initial spot-price window across Axes.clear() redraws.
    if not hasattr(ax, '_btc_initial_price'):
        prices = frame.ChartPrice if display else frame.Coinbase if legacy else frame.Close
        prices = pd.to_numeric(prices, errors='coerce')
        prices = prices[np.isfinite(prices) & (prices > 0)]
        if prices.empty:
            prices = pd.to_numeric(frame.Close, errors='coerce')
            prices = prices[np.isfinite(prices) & (prices > 0)]
        if not prices.empty:
            ax._btc_initial_price = float(prices.iloc[-1])
    if hasattr(ax, '_btc_initial_price'):
        low, high = ax.get_ylim()
        anchor = ax._btc_initial_price
        ax.set_ylim(min(low, anchor - 1000), max(high, anchor + 1000))
    ax.yaxis.set_major_locator(MultipleLocator(500))
    ax.yaxis.set_minor_locator(MultipleLocator(50))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
    ax.set_xlim(start, end + pd.Timedelta(minutes=max(1, minutes*.12)))
    ax.set_title('Actual and predicted BTC price — target time (UTC)')
    ax.set_ylabel('USD'); ax.grid(alpha=.2)
    ax.legend(loc='upper left', fontsize=8)
    ax.tick_params(axis='x',labelrotation=20)


def forecast_movement(rows,step=60):
    """V6.1 price-level differences, at consecutive one-minute issue times."""
    f=pd.DataFrame(sorted(rows,key=lambda r:r['issue_utc']))
    if f.empty: return f
    contiguous=f.issue_utc.diff().between(step-1,step+1)
    f['gap']=f.predicted-f.current
    f['momentum']=f.predicted.diff().where(contiguous)
    f['gap_momentum']=f.gap.diff().where(contiguous)
    f['acceleration']=f.momentum.diff().where(contiguous)
    return f


def draw(fig,axes,scored,row,total,sums,pending,frame=None,pending_rows=None):
    ax=axes.ravel()
    for a in ax: a.clear(); a.grid(alpha=.2)
    f=pd.DataFrame(scored)
    if len(f):
        t=chart_times(f.target_utc)
        ax[3].plot(t,100*(f.actual/f.current-1),label='Actual')
        for k in ('predicted','bias_corrected','affine_corrected','persistence'):
            e=abs(f[k]-f.actual); ax[1].plot(t,e.expanding().mean(),label=k); ax[2].plot(t,e.rolling(60,min_periods=1).mean(),label=k); ax[3].plot(t,100*(f[k]/f.current-1),label=k)
        if 'bias_correction_usd' in f: ax[4].plot(t,f.bias_correction_usd,label='Correction (USD)')
        else:
            ax[4].plot(t,f.alpha,label='Slope'); ax[4].plot(t,10000*f.bias_return,label='Bias (bps)')
        for a in ax[1:5]: a.legend(fontsize=7); a.tick_params(axis='x',labelrotation=20)
    if pending_rows:
        pf=pd.DataFrame([*scored,*pending_rows]).sort_values('target_utc')
        ax[3].clear(); ax[3].grid(alpha=.2)
        pt=chart_times(pf.target_utc)
        if 'actual' in pf: ax[3].plot(pt,100*(pf.actual/pf.current-1),label='Actual',marker='.')
        for k in ('predicted','bias_corrected','affine_corrected','persistence'):
            ax[3].plot(pt,100*(pf[k]/pf.current-1),label=k,marker='.')
        ax[3].legend(fontsize=7)
    if frame is not None: forecast_chart(ax[0],frame,scored,pending_rows or [row])
    for a,title in zip(ax,['Actual + pending forecasts (UTC)','Recent cumulative MAE','Rolling MAE','Returns (%)','Calibration','Session summary']): a.set_title(title)
    ax[5].axis('off'); ax[5].text(0,.95,f"Current: {row['current']:.2f}\nRaw: {row['predicted']:.2f}\nBias-corrected: {row['bias_corrected']:.2f}\nMatured: {total} | Pending: {pending}\nMax normalized feature: {row['max_abs_normalized_feature']:.2f}\nSession MAE (raw/bias/affine/persistence):\n{np.round(sums/total,3) if total else 'Waiting for maturity'}",va='top',transform=ax[5].transAxes)
    if len(ax)>6:
        ax[6].set_title('Forecast momentum / acceleration (USD per step)')
        ax[7].set_title('Return lead-lag (minutes)' if row.get('poll_seconds',60)==60 else 'Lead-lag disabled for irregular rolling samples')
        movement=forecast_movement([*scored, *(pending_rows or [])],step=row.get("poll_seconds",60))
        if len(movement):
            mt=chart_times(movement.target_utc)
            for k,label in [('momentum','Raw momentum'),('gap_momentum','Gap momentum'),('acceleration','Raw acceleration')]:
                ax[6].plot(mt,movement[k],label=label,marker='.',markersize=3)
            contiguous=movement.issue_utc.diff().between(row.get("poll_seconds",60)-1,row.get("poll_seconds",60)+1)
            if 'actual' in movement:
                actual_step=movement.actual.diff().where(contiguous)
                ax[6].plot(mt,actual_step,label='Actual momentum',linestyle='--')
                ax[6].plot(mt,actual_step.diff().where(contiguous),label='Actual acceleration',linestyle=':')
            ax[6].legend(fontsize=7)
        if len(f) and row.get('poll_seconds',60)==60:
            for k,values in lead_lag(scored).items():
                ax[7].plot([int(i) for i in values],[np.nan if v is None else v for v in values.values()],label=k)
            if len(f)>=3: ax[7].legend(fontsize=7)
            ax[7].axvline(0,color='gray',linestyle='--')
    fig.suptitle(fig.get_label() or 'BTC/USD — Live forecasts (UTC)'); fig.canvas.draw_idle()


def fetch_developing(session, history=300):
    """Fetch current one-minute OHLCV including the unfinished candle."""
    r=session.get('https://www.bitstamp.net/api/v2/ohlc/btcusd/',params={'step':60,'limit':min(history,1000),'exclude_current_candle':'false'},timeout=8)
    r.raise_for_status()
    f=pd.DataFrame(r.json()['data']['ohlc']).rename(columns={c.lower():c for c in COLUMNS})[COLUMNS].apply(pd.to_numeric,errors='raise').sort_values('Timestamp').reset_index(drop=True)
    if len(f)<61 or not np.isfinite(f.to_numpy()).all() or not np.all(np.diff(f.Timestamp)==60) or (f[COLUMNS[1:5]]<=0).any().any() or (f.Volume<0).any() or (f.High<f[['Open','Low','Close']].max(axis=1)).any().any() or (f.Low>f[['Open','High','Close']].min(axis=1)).any().any():
        raise ValueError('Invalid developing OHLCV batch')
    if len(f)<history and history>300:
        end=int(f.Timestamp.iloc[0])-60
        start=end-(history-len(f)-1)*60
        chunks=[candles(s,min(s+998*60,end)) for s in range(start,end+1,999*60)]
        f=pd.concat([*chunks,f],ignore_index=True)
    return f


def run_live(model,cfg,meta,scaling,run,window,minimum,poll=5,plot=True,limit=0,identity=None,recovery=None,previous=None,rl_settings=None):
    """Experimental rolling forecasts from developing OHLCV, causal dollar bias correction."""
    engine=Engine(model,cfg,meta,scaling,window,minimum)
    scored=deque(maxlen=300); observations=deque(maxlen=300); count=total=expired=0; sums=np.zeros(4)
    if recovery:
        if recovery.get('live_mode')!='rolling_partial_dollar_bias_v1': raise ValueError('Start a new live session: previous calibration checkpoints are incompatible')
        scored,count,total,sums=restore(engine,recovery,identity)
        observations.extend(recovery.get('observations',[])); expired=recovery.get('expired',0)
    policy=None
    if rl_settings:
        from framework.rl_agent import ForecastPolicy
        policy=ForecastPolicy(**rl_settings,state=recovery.get("rl_agent") if recovery else None)
    initial=count
    saved_display = read(run.path/'live_config.json') if recovery else {}
    poll=saved_display.get('poll',getattr(cfg,'live_poll_seconds',poll))
    analytics, (provider, provider_url, provider_path) = configured_display(cfg,plot,recovery.get('chart_provider') if recovery else None,saved_display.get('analytics'))
    # Never mix observations from different display providers after recovery.
    if recovery and recovery.get('chart_provider', 'Coinbase') != provider:
        observations.clear()
    elif recovery:
        observations = deque((dict(Timestamp=o['Timestamp'], Close=o['Close'], ChartPrice=o.get('ChartPrice', o.get('Coinbase')), ChartTimestamp=o.get('ChartTimestamp', o.get('CoinbaseTimestamp')), ChartProvider=provider) for o in observations), maxlen=300)
    run.logger.info('Actual chart price provider: %s', provider)
    fig = axes = None
    run.save('live_config.json',dict(source='Bitstamp BTC/USD developing OHLCV',live_mode='rolling_partial_dollar_bias_v1',chart_source=f'{provider} BTC/USD spot',chart_price_path=provider_path,poll=poll,horizon_seconds=60*cfg.horizon,calibration="rolling_dollar_bias",calibration_window=window,calibration_minimum=minimum,previous_session=previous,training_mismatch=True,plot=plot,analytics=analytics))
    def checkpoint():
        state=snapshot(engine,scored,count,total,sums,identity)
        state.update(live_mode='rolling_partial_dollar_bias_v1',observations=list(observations),expired=expired,chart_provider=provider)
        if policy: state.update(rl_settings=rl_settings,rl_agent=policy.agent.dump())
        run.save('live_state.json',state)
        run.save('live_summary.json',dict(issued=count,matured=total,expired=expired,pending=len(engine.pending),mae=dict(zip(('raw','bias','affine','persistence'),(sums/total).tolist())) if total else None,recent_diagnostics=diagnostics(scored)))
    if plot:
        import matplotlib.pyplot as plt
        plt.ion()
        exp_name = getattr(run, 'exp_name', None) or getattr(run, 'id', 'Unnamed')
        mode_title = 'Live RL Price Forecast' if policy is not None else 'Live Price Forecast'
        if analytics:
            fig,axes=plt.subplots(num=f"{mode_title} Analytics - Exp. Name: {exp_name}",figsize=(14,10),nrows=4,ncols=2); fig.subplots_adjust(hspace=.65,wspace=.32); fig.show()
        price_fig,price_ax=plt.subplots(num=f"{mode_title} - Exp. Name: {exp_name}",figsize=(12,5)); price_fig.show()
    session=requests.Session(); checkpoint()
    try:
        while True:
            tick=time.monotonic()
            if plot and not plt.fignum_exists(price_fig.number): break
            if fig is not None and not plt.fignum_exists(fig.number):
                fig = axes = None
            try:
                frame=fetch_developing(session,warmup(cfg)) if warmup(cfg)>300 else fetch_developing(session)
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
                    if policy: policy.mature(r,price,logger=run.logger)
                    engine.history.append(price-r['predicted'])
                    scored.append(r); total+=1
                    sums+=np.abs(np.array([r[k] for k in ('predicted','bias_corrected','affine_corrected','persistence')])-price)
                    append(run.path/'live_scores.csv',r)
                row=engine.predict(frame,issue=issue)
                if row:
                    if policy: policy.issue(row,logger=run.logger)
                    row['poll_seconds']=poll; count+=1
                    append(run.path/'live_forecasts.csv',row); checkpoint()
                    run.logger.info('Rolling forecast %s -> %s | actual %.2f predicted %.2f | correction %+.2f | corrected %.2f | matured %d',issue,row['target_utc'],price,row['predicted'],row['bias_correction_usd'],row['bias_corrected'],total)
                    if plot:
                        try:
                            actual=pd.DataFrame(observations); pending=list(engine.pending.values())
                            price_ax.clear(); forecast_chart(price_ax,actual,scored,pending); price_fig.tight_layout(); price_fig.canvas.draw_idle(); price_fig.canvas.flush_events()
                            if fig is not None:
                                draw(fig,axes,scored,row,total,sums,len(pending),frame=actual.drop(columns=['ChartPrice','ChartTimestamp','ChartProvider'],errors='ignore'),pending_rows=pending)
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
