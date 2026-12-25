"""Causal close-to-close research simulator; no exchange execution."""
import numpy as np
from framework.rl_agent import bucket

class TradingEnv:
    def __init__(self, prices, fee_bps=5., slippage_bps=2., funding_bps=1., minutes=60, drawdown_limit=.1, state_threshold=.001):
        self.prices=np.asarray(prices,dtype=float)
        if len(prices)<4 or not np.isfinite(self.prices).all() or min(self.prices)<=0 or not np.isfinite([fee_bps,slippage_bps,funding_bps,drawdown_limit]).all() or min(fee_bps,slippage_bps,funding_bps)<0 or not 0<drawdown_limit<1 or minutes<1: raise ValueError('Invalid trading environment')
        self.cost=(fee_bps+slippage_bps)/10000; self.funding=funding_bps/10000*minutes/480; self.limit=drawdown_limit
        self.state_threshold=state_threshold; self.i=1; self.position=0; self.equity=1.; self.peak=1.; self.done=False
    def state(self): return str((bucket(self.prices[self.i]/self.prices[self.i-1]-1,self.state_threshold),self.position))
    def step(self,action):
        if self.done or action not in (0,1,2): raise ValueError('Invalid action')
        pos=[0,1,-1][action]; p=self.prices; old=self.equity
        turnover=abs(pos-self.position); ret=pos*(p[self.i+1]/p[self.i]-1)-turnover*self.cost-abs(pos)*self.funding
        self.equity*=max(0.,1+ret); self.i+=1; self.position=pos; self.peak=max(self.peak,self.equity)
        self.done=self.i==len(p)-1 or self.equity/self.peak<=1-self.limit
        if self.done: self.equity*=max(0.,1-abs(pos)*self.cost); self.position=0
        reward=(self.equity/old-1)*100 if old else 0.
        return self.state(),reward,self.done
