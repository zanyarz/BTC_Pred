"""Chronological train/test swing policy, tabular Q learning, fixed 1x exposure."""
from framework.trading_env import TradingEnv
from framework.rl_agent import Agent
from framework.live import append

def run_trading_policy(frame,run,args):
    from framework.registry import digest
    minutes=args.rl_trade_minutes
    if minutes<1 or args.rl_episodes<1: raise ValueError('Invalid trading settings')
    # Use only completed bars; timestamp is candle opening time.
    close=frame.set_index('Datetime').Close.resample(f'{minutes}min').agg(['last','count'])
    prices=close.loc[close['count']==minutes,'last'].to_numpy(); split=int(len(prices)*.8)
    if min(split,len(prices)-split)<4: raise ValueError('Insufficient complete swing bars')
    settings=dict(fee_bps=args.rl_fee_bps,slippage_bps=args.rl_slippage_bps,funding_bps=args.rl_funding_bps,minutes=minutes,drawdown_limit=args.rl_drawdown_limit)
    agent=Agent(3,args.seed,args.rl_alpha,args.rl_epsilon)
    for _ in range(args.rl_episodes):
        env=TradingEnv(prices[:split],**settings)
        while not env.done:
            s=env.state(); a=agent.choose(s); ns,r,done=env.step(a); agent.update(s,a,r,None if done else ns)
    run.save('trading_policy.json',dict(agent=agent.dump(),settings=settings,train_bars=split,test_bars=len(prices)-split))
    results={}
    for name,action in [('rl',None),('flat',0),('long',1),('short',2)]:
        env=TradingEnv(prices[split:],**settings); dd=0.
        while not env.done:
            a=agent.choose(env.state(),False) if action is None else action
            _,r,_=env.step(a); dd=max(dd,1-env.equity/env.peak)
            append(run.path/'trading_scores.csv',dict(policy=name,bar=env.i,action=a,equity=env.equity,reward=r))
        results[name]=dict(return_pct=100*(env.equity-1),max_drawdown_pct=100*dd,bars=env.i)
    run.save('trading_summary.json',results); run.logger.info('Trading test: %s',results)
