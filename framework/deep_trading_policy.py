"""Offline forecast-assisted DQN; no exchange execution or online fitting of experts."""
import numpy as np
import pandas as pd
from framework.trading_env import TradingEnv
from framework.trading_policy import plot_trading
from framework.offline_fusion import heldout_rows
from framework.live import (
    append, ask_analytics, ask_price_api,
    load_price_apis, fetch_chart_price
)

def decision_rows(joined,minutes,train_fraction=.8):
    if minutes<1: raise ValueError('Trading interval must be positive')
    rows=joined.sort_index(); rows=rows.loc[rows.index%(60*minutes)==0]
    # Never simulate across missing bars.
    if len(rows)<10 or not np.all(np.diff(rows.index)==60*minutes): raise ValueError('Need contiguous common held-out decision bars; choose compatible experts or smaller interval')
    cut=int(len(rows)*train_fraction)
    if min(cut,len(rows)-cut)<4: raise ValueError('Insufficient held-out decision bars')
    return rows,cut

def choose_input_mode():
    print('1. Market only\n2. Forecast only\n3. Hybrid (market + forecasts)')
    choice=input('Deep RL input mode [3]: ').strip() or '3'
    modes={'1':'market','2':'forecast','3':'hybrid'}
    if choice not in modes: raise ValueError('Invalid Deep RL input mode')
    return modes[choice]

def choose_trading_minutes():
    while True:
        choice=input('Trading interval in minutes [1]: ').strip()
        try:
            minutes=int(choice or '1')
            if minutes > 0: return minutes
        except ValueError:
            pass
        print('Enter a positive integer.')

def market_rows(frame,minutes):
    if minutes<1: raise ValueError('Trading interval must be positive')
    bars=frame.set_index('Datetime').resample(f'{minutes}min').agg(Open=('Open','first'),High=('High','max'),Low=('Low','min'),current=('Close','last'),Volume=('Volume','sum'),count=('Close','count'))
    bars=bars.loc[bars['count']==minutes].copy()
    bars.index=bars.index.as_unit('s').asi8+minutes*60
    bars['market_return']=bars.current.pct_change().fillna(0.)
    bars['market_body']=bars.current/bars.Open-1
    bars['market_range']=(bars.High-bars.Low)/bars.current
    bars['market_volume']=np.log1p(bars.Volume)
    return bars[['current','market_return','market_body','market_range','market_volume']]

def input_features(rows,mode):
    prices=rows.current.to_numpy()
    forecasts=rows.filter(regex='^expert_').to_numpy()/prices[:,None]-1
    market=rows.filter(regex='^market_').to_numpy()
    if mode=='market': return market
    if mode=='forecast': return forecasts
    if mode=='hybrid': return np.column_stack((market,forecasts))
    raise ValueError('Invalid Deep RL input mode')

def run_deep_trading(root,experts,run,args,cfg,path=None):
    from framework.deep_rl_agent import DeepAgent, effective_replay_config
    from framework.deep_rl_state import lookback, make_state
    import requests

    from framework.live import configured_display
    analytics,(provider,provider_url,provider_path)=configured_display(run.cfg,True)

    minutes=args.rl_trade_minutes
    from framework.data_loader import load_data
    mode=getattr(args,'deep_input_mode','hybrid')
    if mode=='market':
        joined=market_rows(load_data(path,args.days or None),minutes); sources=[]
    else:
        joined,sources=heldout_rows(root,experts,minutes)
        if mode=='hybrid':
            market=market_rows(load_data(path,experts[0].cfg.historical_days),minutes)
            joined=joined.join(market.drop(columns='current'),how='inner')
    rows,cut=decision_rows(joined,minutes,args.trading_train_fraction)
    prices=rows.current.to_numpy()
    features=input_features(rows,mode)
    center=features[:cut].mean(0); scale=np.maximum(features[:cut].std(0),1e-8)
    features=((features-center)/scale).astype('float32')
    settings=dict(fee_bps=args.rl_fee_bps,slippage_bps=args.rl_slippage_bps,funding_bps=args.rl_funding_bps,minutes=minutes,drawdown_limit=args.rl_drawdown_limit)
    configured_cfg=dict(cfg)
    n=lookback(cfg)
    start=max(1,n-1)
    if cut-start<3 or len(rows)-cut<4:
        raise ValueError('Insufficient train/test bars for DQN lookback')
    cfg=effective_replay_config(configured_cfg,cut)
    run.logger.info('Deep RL replay: train bars=%d | max transitions/episode=%d | warmup=%d -> %d | batch=%d -> %d',cut,cut-start-1,configured_cfg['replay_warmup'],cfg['replay_warmup'],configured_cfg['batch_size'],cfg['batch_size'])
    if (cut-start-1)*cfg['episodes'] < cfg['replay_warmup']:
        run.logger.warning('Insufficient maximum replay transitions for configured warmup; replay sizes remain unchanged.')
    agent=DeepAgent(features.shape[1]+1,cfg)
    def state(env,offset):
        end=offset+env.i+1
        return make_state(features[end-n:end],env.position,cfg)
    run.save('deep_rl_config.json',dict(input_mode=mode,profile=args.rl_config,config=cfg,configured_config=configured_cfg,settings=settings,experts=[e.identity for e in experts],sources=sources,train_bars=cut,test_bars=len(rows)-cut,center=center.tolist(),scale=scale.tolist(),first_issue=int(rows.index[0]),test_first_issue=int(rows.index[cut]),warning=('Market-only uses selected market history; match dates before comparing modes.' if mode=='market' else 'Expert reserved test data repurposed; not independent final research test. Forecast horizons are native expert horizons.')))
    rewards=[]
    for episode in range(cfg['episodes']):
        env=TradingEnv(prices[:cut],**settings); env.i=start; total=0.; losses=[]
        while not env.done:
            s=state(env,0); a=agent.choose(s); _,r,done=env.step(a); loss=agent.observe(s,a,r,state(env,0),done); total+=r
            if loss is not None: losses.append(loss)
        if losses: agent.lr_feedback(total / max(1, env.i-start))
        rewards.append(total); row=dict(episode=episode+1,reward=total,updates=agent.updates,loss=float(np.mean(losses)) if losses else None)
        append(run.path/'deep_rl_training.csv',row); run.logger.info('Deep RL episode: %s',row)
    if not agent.updates: raise ValueError('No DQN updates; increase history or episodes, or reduce replay warmup')
    agent.model.save(run.path/'deep_rl.keras'); agent.target.save(run.path/'deep_rl_target.keras')
    run.save('deep_rl_state.json',dict(steps=agent.steps,updates=agent.updates,rng=agent.rng.bit_generator.state,lr_controller=agent.lr_state()))
    np.savez_compressed(run.path/'deep_rl_replay.npz',**dict(zip(('states','actions','rewards','next_states','done'),map(np.asarray,zip(*agent.replay)))))
    results={}; histories={}
    for name,action in [('rl',None),('flat',0),('long',1),('short',2)]:
        env=TradingEnv(prices[cut:],**settings); dd=0.; histories[name]=[(env.i,env.equity,0.,None)]
        while not env.done:
            a=agent.choose(state(env,cut),False) if action is None else action
            _,r,_=env.step(a); dd=max(dd,1-env.equity/env.peak); histories[name].append((env.i,env.equity,100*(1-env.equity/env.peak),a))
            append(run.path/'trading_scores.csv',dict(policy=name,bar=env.i,action=a,equity=env.equity,reward=r))
        results[name]=dict(return_pct=100*(env.equity-1),max_drawdown_pct=100*dd,bars=env.i)
    run.save('trading_summary.json',results); run.logger.info('Deep RL trading test: %s',results)
    title=f'Offline {mode.title()} Deep RL Trading Policy Analytics - Exp. Name: {run.exp_name or run.id}'
    subtitle=f'RL profile: {args.rl_config} | {minutes}-minute bars | {cfg["episodes"]} episodes | {len(experts)} frozen experts | {args.trading_train_fraction:.0%} train split\nExperiment ID: {run.id}'
    try:
        with requests.Session() as session:
            spot = float(fetch_chart_price(
                session, provider_url, provider_path
            ))
        subtitle += f'\\nCurrent spot ({provider}): ${spot:,.2f} | Display only'
    except Exception as exc:
        run.logger.warning("Chart price unavailable: %s", exc)
        subtitle += f'\\nCurrent spot ({provider}): unavailable'

    plot_trading(
        run.path, prices[cut:], rewards, histories,
        results, title, subtitle,
        timestamps=pd.to_datetime(
            rows.index[cut:], unit='s', utc=True
        ),
        timestamp_label='UTC decision close',
        analytics=analytics
    )
    run.logger.info("Trading price plot: %s", run.path / "trading_price.png")
    if analytics:
        run.logger.info("Trading dashboard: %s", run.path / "trading_dashboard.png")
