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
    completed=close.loc[close['count']==minutes,'last']; prices=completed.to_numpy(); split=int(len(prices)*args.trading_train_fraction)
    if min(split,len(prices)-split)<4: raise ValueError('Insufficient complete swing bars')
    settings=dict(fee_bps=args.rl_fee_bps,slippage_bps=args.rl_slippage_bps,funding_bps=args.rl_funding_bps,minutes=minutes,drawdown_limit=args.rl_drawdown_limit,state_threshold=args.rl_state_threshold)
    agent=Agent(3,args.seed,args.rl_alpha,args.rl_epsilon,gamma=args.rl_gamma)
    episode_rewards=[]
    for _ in range(args.rl_episodes):
        total_reward=0.
        env=TradingEnv(prices[:split],**settings)
        while not env.done:
            s=env.state(); a=agent.choose(s); ns,r,done=env.step(a); agent.update(s,a,r,None if done else ns); total_reward+=r
        episode_rewards.append(total_reward)
    run.save('trading_policy.json',dict(agent=agent.dump(),settings=settings,train_bars=split,test_bars=len(prices)-split))
    results={}; histories={}
    for name,action in [('rl',None),('flat',0),('long',1),('short',2)]:
        env=TradingEnv(prices[split:],**settings); dd=0.
        histories[name]=[(env.i,env.equity,0.,None)]
        while not env.done:
            a=agent.choose(env.state(),False) if action is None else action
            _,r,_=env.step(a); dd=max(dd,1-env.equity/env.peak)
            histories[name].append((env.i,env.equity,100*(1-env.equity/env.peak),a))
            append(run.path/'trading_scores.csv',dict(policy=name,bar=env.i,action=a,equity=env.equity,reward=r))
        results[name]=dict(return_pct=100*(env.equity-1),max_drawdown_pct=100*dd,bars=env.i)
    run.save('trading_summary.json',results); run.logger.info('Trading test: %s',results)

    exp_name = getattr(run, 'exp_name', None) or getattr(run, 'id', run.path.name)
    title = f"Offline RL Trading Policy Analytics (Tabular Q-learning) - Exp. Name: {exp_name}"
    subtitle = (f"Profile: {getattr(run, 'profile_name', None) or 'default'} | BTC/USD | "
                f"{minutes}-minute bars | {args.rl_episodes} episodes | {args.trading_train_fraction:.0%} train chronological split\n"
                f"Experiment ID: {run.path.name}")
    plot_trading(run.path, prices[split:], episode_rewards, histories, results, title, subtitle, timestamps=completed.index[split:])
    run.logger.info('Trading dashboard: %s', run.path/'trading_dashboard.png')

def plot_trading(path, prices, episode_rewards, histories, results, title=None, subtitle=None, timestamps=None, timestamp_label="UTC bar opening time", live=False, windows=None, decisions=None, analytics=True):
    import matplotlib.pyplot as plt
    import numpy as np
    decision_rows = decisions if decisions is not None else [(bar-1,a) for bar,_,_,a in histories['rl'] if a is not None]
    fig=axes=None
    if analytics:
        fig, axes = windows[0] if windows else plt.subplots(3, 2, num=title or f'Offline RL Trading Policy Analytics - Exp. Name: {path.name}', figsize=(15,10), layout='constrained')
        ax=axes.ravel()
        for a in ax: a.clear()
        fig.suptitle((title or f'Offline RL Trading Policy Analytics (Tabular Q-learning) - Exp. Name: {path.name}') + ('\n' + subtitle if subtitle else ''), fontsize=12)
        ax[0].plot(range(1,len(episode_rewards)+1),episode_rewards,marker='o',markersize=3)
        ax[0].set(title='Settled transition reward' if live else 'Training episode reward',xlabel='Transition' if live else 'Episode',ylabel='Reward (%)' if live else 'Sum of step rewards (%)')
        for name,rows in histories.items():
            if not rows: continue
            bars,equity,dd,_=zip(*rows); equity=np.asarray(equity)
            ax[1].plot(bars,equity,label=name); ax[2].plot(bars,100*(equity-1),label=name); ax[3].plot(bars,dd,label=name)
        for i,panel_title,ylabel in [(1,'Test equity','Equity (initial = 1)'),(2,'Cumulative return','Return (%)'),(3,'Drawdown','Drawdown (%)')]:
            ax[i].set(title=panel_title.replace('Test','Live') if live else panel_title,xlabel='Live bar' if live else 'Test bar',ylabel=ylabel); ax[i].legend()
        ax[4].plot(range(len(prices)),prices,color='gray',label='BTC close')
        for action,label,marker,color in [(0,'Flat','o','gray'),(1,'Long','^','green'),(2,'Short','v','red')]:
            indices=[i for i,a in decision_rows if a==action]
            ax[4].scatter(indices,[prices[i] for i in indices],label=label,marker=marker,color=color,s=25)
        ax[4].set(title='RL decisions at decision close',xlabel='Live bar' if live else 'Test bar',ylabel='BTC price (USD)'); ax[4].legend()
        names=list(results); x=np.arange(len(names))
        ax[5].bar(x-.18,[results[n]['return_pct'] for n in names],.36,label='Return (%)')
        ax[5].bar(x+.18,[results[n]['max_drawdown_pct'] for n in names],.36,label='Max drawdown (%)')
        ax[5].set_xticks(x,names); ax[5].set_title('Live performance' if live else 'Final test performance'); ax[5].legend()
        for a in ax: a.grid(alpha=.2)
        fig.savefig(path/'trading_dashboard.png',dpi=150)
    # The environment records the resulting bar; the decision occurs one bar earlier.
    main_title=(title or f'Offline RL Trading Policy Analytics - Exp. Name: {path.name}').replace(' Analytics','')
    main, price_ax=windows[1] if windows else plt.subplots(num=main_title,figsize=(14,6),layout='constrained')
    price_ax.clear()
    main.suptitle(main_title + ('\n' + subtitle if subtitle else ''),fontsize=12)
    x=np.asarray(timestamps) if timestamps is not None else np.arange(len(prices))
    prices=np.asarray(prices)
    price_ax.plot(x,prices,label='Actual BTC close',color='steelblue',linewidth=1.5)
    for action,label,marker,color in [(1,'Long / Buy','^','green'),(2,'Short / Sell','v','red'),(0,'Flat / No position','o','gray')]:
        indices=np.asarray([i for i,a in decision_rows if a==action],dtype=int)
        price_ax.scatter(x[indices],prices[indices],label=label,marker=marker,color=color,s=55,zorder=3)
    price_ax.set(xlabel=timestamp_label if timestamps is not None else 'Test bar',ylabel='BTC price (USD)',title=('Live' if live else 'Historical test') + ' prices and agent target positions (decisions at bar close)')
    price_ax.grid(alpha=.25); price_ax.legend()
    if timestamps is not None: main.autofmt_xdate()
    main.savefig(path/'trading_price.png',dpi=150)
    if live:
        for window in (fig,main):
            if window is not None: window.canvas.draw_idle()
        plt.pause(.01)
    else: plt.show(block=True)
    return ((fig,axes),(main,price_ax))
