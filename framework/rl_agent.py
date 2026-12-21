"""Small reproducible tabular RL/bandit policies; JSON-only recovery."""
import math
import numpy as np

class Agent:
    def __init__(self, actions, seed=42, alpha=.1, epsilon=.1, gamma=.95, state=None):
        if actions < 2 or not (0 < alpha <= 1 and 0 <= epsilon <= 1 and 0 <= gamma <= 1):
            raise ValueError('Invalid RL settings')
        self.actions=actions; self.alpha=alpha; self.epsilon=epsilon; self.gamma=gamma
        self.rng=np.random.default_rng(seed); self.q={}; self.updates=0
        if state is not None:
            if state['actions']!=actions or state['alpha']!=alpha or state['epsilon']!=epsilon or state['gamma']!=gamma: raise ValueError('RL settings mismatch')
            self.q=state['q']; self.updates=state['updates']; self.rng.bit_generator.state=state['rng']
    def values(self,s): return self.q.setdefault(str(s),[0.]*self.actions)
    def choose(self,s,learn=True):
        v=self.values(s)
        if learn and self.rng.random()<self.epsilon: return int(self.rng.integers(self.actions))
        return int(np.argmax(v))
    def update(self,s,a,reward,next_state=None):
        if not math.isfinite(reward) or not 0<=a<self.actions: raise ValueError('Invalid RL transition')
        v=self.values(s); target=reward+(self.gamma*max(self.values(next_state)) if next_state is not None else 0.)
        v[a]+=self.alpha*(target-v[a]); self.updates+=1
    def dump(self): return dict(actions=self.actions,alpha=self.alpha,epsilon=self.epsilon,gamma=self.gamma,q=self.q,updates=self.updates,rng=self.rng.bit_generator.state)

def bucket(value, threshold=.001): return -1 if value < -threshold else 1 if value > threshold else 0

class ForecastPolicy:
    """Delayed contextual bandit: baseline, bounded corrections, or expert selection."""
    def __init__(self, count=0, cap=.002, seed=42, alpha=.1, epsilon=.1, state=None):
        if not 0<cap<=.02: raise ValueError('RL correction cap must be in (0, .02]')
        self.count=count; self.cap=cap
        self.agent=Agent(3+count,seed,alpha,epsilon,0.,state=state)
    def issue(self,row,prices=(),horizons=(),horizon=1):
        c=row['current']; p=row['predicted']; s=str(bucket(p/c-1)); a=self.agent.choose(s)
        candidates=[p,p-c*self.cap,p+c*self.cap]
        candidates.extend(c*math.exp(horizon*math.log(v/c)/h) for v,h in zip(prices,horizons))
        if len(candidates)!=self.agent.actions: raise ValueError('Expert count mismatch')
        chosen=max(c*1e-6,candidates[a]); row.update(rl_state=s,rl_action=a,rl_baseline=p,rl_prediction=chosen)
        row['predicted']=chosen
        return row
    def mature(self,row,actual):
        if 'rl_action' in row:
            reward=(abs(row['rl_baseline']-actual)-abs(row['rl_prediction']-actual))/row['current']*1000
            self.agent.update(row['rl_state'],row['rl_action'],float(np.clip(reward,-10,10)))
