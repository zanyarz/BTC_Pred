"""Live close-to-close paper trading. Decisions use completed bars only.
No exchange orders, historical replay, or updates to forecasting experts.
"""
import time
import copy
from framework.async_training import TrainingWorker
import numpy as np
import pandas as pd
from framework.rl_agent import Agent, bucket
from framework.forecast_context import latest, warmup
from framework.live import candles, append, make_features, reconstruct, ask_analytics, ask_price_api, load_price_apis, fetch_chart_price
from framework.device import device_call, model_inputs
from framework.deep_trading_policy import market_rows, input_features


def settle(account, action, current, following, settings):
    """Same cost and reward convention as TradingEnv, without a finite episode."""
    pos = (0, 1, -1)[action]
    cost = (settings['fee_bps'] + settings['slippage_bps']) / 10000
    funding = settings['funding_bps'] / 10000 * settings['minutes'] / 480
    old = account['equity']
    equity = old * max(0., 1 + pos*(following/current-1) - abs(pos-account['position'])*cost - abs(pos)*funding)
    peak = max(account['peak'], equity)
    done = equity/peak <= 1-settings['drawdown_limit']
    if done:
        equity *= max(0., 1-abs(pos)*cost)
        pos = 0
    account.update(equity=equity, peak=peak, position=pos, done=done)
    return (equity/old-1)*100 if old else 0.


def reconcile_gap(accounts, pending, last, end, current, settings):
    """Mark the last committed paper action to the new close; never train on a gap."""
    elapsed=(end-last)//60
    if elapsed<=settings['minutes'] or (end-last)%(settings['minutes']*60):
        raise ValueError('Invalid recovery gap')
    previous,_,actions=pending
    rows=[]
    for k,a in actions.items():
        old=accounts[k]['equity']
        settle(accounts[k],a,previous,current,dict(settings,minutes=elapsed))
        rows.append(dict(policy=k,decision_close=last,recovery_close=end,
                         missed_boundaries=elapsed//settings['minutes']-1,
                         action=a,previous_price=previous,price=current,
                         equity_before=old,equity=accounts[k]['equity']))
    return rows


def completed_frame(end, minutes, fetch=candles, history=1, feature_warmup=300):
    # Two full decision bars plus sufficient causal feature warmup.
    start = end - max((history+1)*minutes, (history-1)*minutes+feature_warmup)*60
    chunks = [fetch(s, min(s+998*60, end-60)) for s in range(start,end,999*60)]
    frame = pd.concat(chunks, ignore_index=True)
    if not np.array_equal(frame.Timestamp.to_numpy(), np.arange(start,end,60)):
        raise ValueError('Missing completed candles')
    frame['Datetime'] = pd.to_datetime(frame.Timestamp,unit='s',utc=True)
    return frame


def observation(frame, minutes, mode, experts):
    bars = market_rows(frame,minutes)
    row = bars.iloc[-1:].copy()
    current = float(row.current.iloc[0])
    if mode != 'market':
        for i,e in enumerate(experts):
            f = make_features(frame.tail(warmup(e.cfg)),e.cfg.feature_set)
            if list(f.columns)!=e.meta['features']: raise ValueError('Expert feature mismatch')
            x = latest(f,e.cfg,e.meta).astype('float32')
            if not np.isfinite(x).all(): raise ValueError('Invalid expert inputs')
            raw = float(np.asarray(device_call('trading expert inference',e.model,model_inputs(e.model, x[None]),training=False)).reshape(-1)[0])
            pred = float(reconstruct(current,raw*e.scale['scale']+e.scale['center'],e.cfg.target))
            if not np.isfinite(pred) or pred<=0: raise ValueError('Invalid expert forecast')
            row[f'expert_{i}'] = pred
    return current, float(row.market_return.iloc[0]), input_features(row,mode)[0]


def run_online_trading(run,args,experts=(),cfg=None):
    from framework.deep_rl_agent import DeepAgent
    from framework.deep_rl_state import lookback, make_state
    from framework.trading_recovery import NEW_DEFAULTS
    for key,value in NEW_DEFAULTS.items():
        if not hasattr(args,key): setattr(args,key,value)
    n=lookback(cfg) if cfg is not None else 1
    minutes=args.rl_trade_minutes
    settings=dict(minutes=minutes,fee_bps=args.rl_fee_bps,slippage_bps=args.rl_slippage_bps,funding_bps=args.rl_funding_bps,drawdown_limit=args.rl_drawdown_limit)
    if minutes<1 or args.live_limit<0 or not np.isfinite(list(settings.values())).all() or min(args.rl_fee_bps,args.rl_slippage_bps,args.rl_funding_bps)<0 or not 0<args.rl_drawdown_limit<1: raise ValueError('Invalid online trading settings')
    mode=args.deep_input_mode if cfg is not None else 'market'
    if mode!='market' and not experts: raise ValueError('Forecast inputs require experts')
    run.save('online_trading_config.json',dict(settings=settings,mode=mode,deep_config=cfg,experts=[e.identity for e in experts],cold_start=True))
    accounts={k:dict(equity=1.,peak=1.,position=0,done=False) for k in ('rl','flat','long','short')}
    agent=Agent(3,args.seed,args.rl_alpha,args.rl_epsilon,gamma=args.rl_gamma) if cfg is None else None
    from framework.trading_recovery import configure, checkpoint, restore
    configure(run,args,"online_classical" if cfg is None else "online_deep",experts,cfg)
    saved=restore(run)
    pending=None; count=0; last=None; chart=None
    if saved is not None:
        accounts=saved["accounts"]; count=saved["count"]; last=saved["last"]; pending=saved["pending"]
        if cfg is None: agent=Agent(3,args.seed,args.rl_alpha,args.rl_epsilon,gamma=args.rl_gamma,state=saved["agent"])
        else:
            agent=DeepAgent(saved["width"],cfg,online=True); restore(run,agent)
            if pending is not None: pending[1]=np.asarray(pending[1],dtype=np.float32)
        if accounts["rl"]["done"]: return
    # Start at the next boundary, not a historical close preceding launch.
    from framework.live import configured_display
    analytics,provider=configured_display(args,not args.no_live_plot,(saved or {}).get('chart_provider'))
    run.logger.info('Actual chart price provider: %s (display only)',provider[0])
    first_end=last+minutes*60 if last is not None else (int(time.time())//(minutes*60)+1)*minutes*60
    # After a missed close, wait for a new decision boundary rather than backdate a trade.
    if last is not None and int((time.time()-args.candle_grace_seconds)//(minutes*60))*minutes*60>first_end:
        first_end=(int(time.time())//(minutes*60)+1)*minutes*60
    run.logger.info('Waiting for decision close %s; live monitoring starts now',pd.to_datetime(first_end,unit='s',utc=True))
    deadline=time.monotonic()+args.live_limit*60 if args.live_limit else float('inf')
    display_times=[]; display_prices=[]
    if not args.no_live_plot:
        import matplotlib.pyplot as plt
        plt.ion(); chart=dict(windows=None, timestamps=[], prices=[], rewards=[], histories={k:[(0,v['equity'],100*(1-v['equity']/v['peak']),None)] for k,v in accounts.items()}, decisions=[], max_dd={k:0. for k in accounts})
        from framework.trading_policy import plot_trading
        name=getattr(run,"exp_name",None) or getattr(run,"id",None) or run.path.name
        title=f"Live Online RL Trading Policy Analytics ({'Tabular Q-learning' if cfg is None else 'Double DQN'}) - Exp. Name: {name}"
        subtitle=f"BTC/USD | {minutes}-minute bars | {mode} | Experiment ID: {run.path.name}"
        def draw(snapshot):
            results={k:dict(return_pct=100*(v["equity"]-1),max_drawdown_pct=chart["max_dd"][k]) for k,v in snapshot.items()}
            if chart["windows"] and chart["windows"][0][0] is not None and not plt.fignum_exists(chart["windows"][0][0].number):
                chart["windows"]=( (None,None),chart["windows"][1])
            chart["windows"]=plot_trading(run.path,chart["prices"],chart["rewards"],chart["histories"],results,title,subtitle,timestamps=chart["timestamps"],timestamp_label="UTC decision close",live=True,windows=chart["windows"],decisions=chart["decisions"],analytics=analytics and (not chart["windows"] or chart["windows"][0][0] is not None))
            refresh_price()
        def refresh_price():
            ax=chart['windows'][1][1]
            line=next((line for line in ax.lines if line.get_gid()=='live_spot'),None)
            if line is None:
                line,=ax.plot([],[],label=f'{provider[0]} live spot (display only)',color='tab:orange',gid='live_spot')
                ax.legend()
            line.set_data(display_times,display_prices)
            from matplotlib import dates as mdates
            from matplotlib.ticker import MultipleLocator, StrMethodFormatter
            ax.relim(); ax.autoscale_view()
            if display_prices:
                if not hasattr(ax, '_btc_initial_price'):
                    ax._btc_initial_price = float(display_prices[0])
                low, high = ax.get_ylim()
                anchor = ax._btc_initial_price
                ax.set_ylim(anchor - 1000, anchor + 1000)
                start = min(display_times + chart['timestamps'])
                end = max(display_times + chart['timestamps'])
                ax.set_xlim(start.floor('min'), end + pd.Timedelta(minutes=1))
            else:
                now = pd.Timestamp.now(tz='UTC')
                ax.set_xlim(now.floor('min'), now + pd.Timedelta(minutes=1))
            ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1, tz='UTC'))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz='UTC'))
            ax.yaxis.set_major_locator(MultipleLocator(500))
            ax.yaxis.set_minor_locator(MultipleLocator(50))
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
            ax.set_xlabel('Time (UTC)')
            ax.tick_params(axis='x', labelrotation=20)
            ax.grid(alpha=.2)
            ax.grid(which='minor', axis='y', alpha=.12)
            ax.legend(loc='upper left', fontsize=8)
            ax.figure.canvas.draw_idle()
        draw(copy.deepcopy(accounts))
    def work(end):
        nonlocal agent, pending, count, last
        started=time.monotonic()
        settled=None
        feature_warmup=max([args.trading_feature_warmup]+[warmup(e.cfg) for e in experts])
        frame=completed_frame(end,minutes,history=n,feature_warmup=feature_warmup) if feature_warmup!=300 else (completed_frame(end,minutes) if n==1 else completed_frame(end,minutes,history=n))
        current,ret,features=observation(frame,minutes,mode,experts)
        if not np.isfinite(features).all(): raise ValueError('Invalid trading features')
        # Fixed causal transform: no fitting on future live observations.
        features=np.clip(features,-100,100).astype('float32')
        history=[features]
        if n>1:
            history=[]
            for i in range(n-1,0,-1):
                _,_,past=observation(frame.loc[frame.Timestamp<end-i*minutes*60],minutes,mode,experts)
                history.append(np.clip(past,-100,100).astype('float32'))
            history.append(features)
        def state():
            pos=accounts['rl']['position']
            return str((bucket(ret,args.rl_state_threshold),pos)) if cfg is None else make_state(history,pos,cfg)
        if agent is None: agent=DeepAgent(len(features)+1,cfg,online=True)
        if pending is not None and end>last+minutes*60:
            for row in reconcile_gap(accounts,pending,last,end,current,settings):
                append(run.path/'trading_gaps.csv',row)
            run.logger.warning('Recovery gap | previous=%d | resumed=%d | no RL transition',last,end)
            pending=None
            run.save('trading_summary.json',{k:dict(return_pct=100*(v['equity']-1),drawdown_pct=100*(1-v['equity']/v['peak']),**v) for k,v in accounts.items()})
            if accounts['rl']['done']:
                checkpoint(run,agent,dict(accounts=accounts,count=count,last=end,pending=None,width=len(features)+1,chart_provider=provider[0]),deep=cfg is not None)
                return dict(end=end,current=current,settled=None,actions=None,accounts=copy.deepcopy(accounts),terminal=True,duration=time.monotonic()-started)
        if pending is not None:
            previous,old_state,actions=pending
            reward=None
            for k,a in actions.items():
                r=settle(accounts[k],a,previous,current,settings)
                if k=='rl': reward=r
                append(run.path/'trading_scores.csv',dict(policy=k,decision_close=last,maturity_close=end,action=a,price=current,equity=accounts[k]['equity'],reward=r))
            done=accounts['rl']['done']; ns=state()
            loss=None
            if cfg is None: agent.update(old_state,actions['rl'],reward,None if done else ns)
            else:
                # Reward belongs to the policy before this transition's training.
                # Adjust LR before the next optimizer update.
                if agent.updates and len(agent.replay)+1 >= cfg['replay_warmup'] and (agent.steps+1)%cfg['train_interval']==0:
                    agent.lr_feedback(reward)
                loss=agent.observe(old_state,actions['rl'],reward,ns,done)
            count+=1
            run.logger.info('Online trading | settled=%d | reward=%.6f | equity=%.6f | updates=%d | loss=%s',count,reward,accounts['rl']['equity'],agent.updates,loss)
            settled=(last,previous,actions.copy(),reward,copy.deepcopy(accounts))
            run.save('trading_summary.json',{k:dict(return_pct=100*(v['equity']-1),drawdown_pct=100*(1-v['equity']/v['peak']),**v) for k,v in accounts.items()})
            if done:
                checkpoint(run,agent,dict(accounts=accounts,count=count,last=end,pending=None,width=len(features)+1,chart_provider=provider[0]),deep=cfg is not None)
                return dict(end=end,current=current,settled=settled,actions=None,accounts=copy.deepcopy(accounts),terminal=True,duration=time.monotonic()-started)
        if int((time.time()-args.candle_grace_seconds)//(minutes*60))*minutes*60 != end:
            raise RuntimeError('Decision processing crossed the next boundary')
        s=state(); actions={'rl':agent.choose(s)}
        actions.update({k:a for k,a in [('flat',0),('long',1),('short',2)] if not accounts[k]['done']})
        pending=(current,s,actions); last=end
        checkpoint(run,agent,dict(accounts=accounts,count=count,last=last,pending=[current,s.tolist() if cfg is not None else s,actions],width=len(features)+1,chart_provider=provider[0]),deep=cfg is not None)
        run.logger.info('Paper decision | close=%d | price=%.2f | action=%d',end,current,actions['rl'])
        return dict(end=end,current=current,settled=settled,actions=actions.copy(),accounts=copy.deepcopy(accounts),terminal=False,duration=time.monotonic()-started)

    # Worker exclusively owns agent, accounts, pending transitions and persistence.
    # The serving thread consumes committed snapshots and owns all Matplotlib calls.
    worker=TrainingWorker()
    monitor=TrainingWorker() if chart else None
    next_display=0.
    def spot():
        import requests
        with requests.Session() as session:
            return fetch_chart_price(session,provider[1],provider[2]),time.time()
    published_last=last
    generation=count
    def publish(result):
        nonlocal published_last,generation
        published_last=result['end']; generation+=1
        run.logger.info('Published trading generation %d | processing/checkpoint %.3fs',generation,result['duration'])
        if chart:
            end=result['end']; current=result['current']; settled=result['settled']
            if settled is not None:
                old_end,previous,actions,reward,snapshot=settled
                if not chart['prices']:
                    chart['timestamps'].append(pd.to_datetime(old_end,unit='s',utc=True)); chart['prices'].append(previous)
                    chart['decisions'].append((0,actions['rl']))
                chart['timestamps'].append(pd.to_datetime(end,unit='s',utc=True)); chart['prices'].append(current)
                chart['rewards'].append(reward)
                for k,v in snapshot.items():
                    dd=100*(1-v['equity']/v['peak']); chart['max_dd'][k]=max(chart['max_dd'][k],dd)
                    chart['histories'][k].append((len(chart['prices'])-1,v['equity'],dd,actions.get(k)))
            if not chart['prices']:
                chart['timestamps'].append(pd.to_datetime(end,unit='s',utc=True)); chart['prices'].append(current)
                for k,v in result['accounts'].items(): chart['histories'][k]=[(0,v['equity'],100*(1-v['equity']/v['peak']),None)]
            if result['actions'] is not None:
                chart['decisions'].append((len(chart['prices'])-1,result['actions']['rl']))
            draw(result['accounts'])
        return result['terminal']
    try:
        while True:
            if chart and chart['windows'] and not plt.fignum_exists(chart['windows'][1][0].number): break
            result=worker.poll()
            if result is not None and publish(result): break
            if monitor is not None:
                try:
                    tick=monitor.poll()
                    if tick is not None:
                        price,stamp=tick
                        display_times.append(pd.to_datetime(stamp,unit='s',utc=True)); display_prices.append(price)
                        refresh_price()
                        run.logger.info('Live spot | %s | %.2f',provider[0],price)
                except Exception as exc:
                    run.logger.warning('Live chart observation unavailable: %s',exc)
                if monitor.job is None and time.monotonic()>=next_display and time.monotonic()<deadline:
                    monitor.submit(spot); next_display=time.monotonic()+args.live_poll_seconds
            if time.monotonic()>=deadline:
                if worker.job is None:
                    run.logger.info('Live time limit reached'); break
            elif worker.job is None:
                end=int((time.time()-args.candle_grace_seconds)//(minutes*60))*minutes*60
                if end>=first_end and published_last!=end:
                    if published_last is not None and end!=published_last+minutes*60 and not (saved is not None and generation==saved['count']):
                        raise RuntimeError('Missed decision boundary; stopping rather than inventing trades')
                    run.logger.info('Submitting trading generation %d | close=%d',generation+1,end)
                    worker.submit(work,end)
            if chart: plt.pause(.1)
            else: time.sleep(.1)
    except KeyboardInterrupt:
        run.logger.info('Stopping online trading session; waiting for in-flight checkpoint')
    finally:
        if monitor is not None: monitor.close()
        worker.close()
        result=worker.poll()
        if result is not None:
            # Do not recreate closed windows during shutdown.
            if not chart or not chart['windows'] or plt.fignum_exists(chart['windows'][1][0].number): publish(result)
