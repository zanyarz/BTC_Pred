"""Small reproducible tabular RL/bandit policies; JSON-only recovery."""
import math
import numpy as np

class Agent:
    def __init__(self, actions, seed=42, alpha=.1, epsilon=.1, gamma=.95, state=None):
        if actions < 2 or not (0 < alpha <= 1 and 0 <= epsilon <= 1 and 0 <= gamma <= 1):
            raise ValueError('Invalid RL settings')
        self.actions=actions; self.alpha=alpha; self.epsilon=epsilon; self.gamma=gamma
        self.rng=np.random.default_rng(seed); self.q={}; self.updates=0; self.cumulative_reward=0.; self.reward_start_update=0
        if state is not None:
            if state['actions']!=actions or state['alpha']!=alpha or state['epsilon']!=epsilon or state['gamma']!=gamma: raise ValueError('RL settings mismatch')
            self.q=state['q']; self.updates=state['updates']; self.cumulative_reward=state.get('cumulative_reward',0.); self.reward_start_update=state.get('reward_start_update',self.updates); self.rng.bit_generator.state=state['rng']
    def values(self,s): return self.q.setdefault(str(s),[0.]*self.actions)
    def choose(self,s,learn=True):
        v=self.values(s)
        if learn and self.rng.random()<self.epsilon: return int(self.rng.integers(self.actions))
        return int(np.argmax(v))
    def update(self,s,a,reward,next_state=None):
        if not math.isfinite(reward) or not 0<=a<self.actions: raise ValueError('Invalid RL transition')
        v=self.values(s); target=reward+(self.gamma*max(self.values(next_state)) if next_state is not None else 0.)
        v[a]+=self.alpha*(target-v[a]); self.updates+=1; self.cumulative_reward+=reward
    def dump(self): return dict(actions=self.actions,alpha=self.alpha,epsilon=self.epsilon,gamma=self.gamma,q=self.q,updates=self.updates,cumulative_reward=self.cumulative_reward,reward_start_update=self.reward_start_update,rng=self.rng.bit_generator.state)

def bucket(value, threshold=.001): return -1 if value < -threshold else 1 if value > threshold else 0

class ForecastPolicy:
    """Delayed contextual bandit: baseline, bounded corrections, or expert selection."""
    def __init__(self, count=0, cap=.002, seed=42, alpha=.1, epsilon=.1, state=None, threshold=.001):
        if not 0<cap<=.02: raise ValueError('RL correction cap must be in (0, .02]')
        self.count=count; self.cap=cap; self.threshold=threshold
        self.agent=Agent(3+count,seed,alpha,epsilon,0.,state=state)
    def issue(self,row,prices=(),horizons=(),horizon=1,logger=None):
        c=row['current']; p=row['predicted']; s=str(bucket(p/c-1,self.threshold)); a=self.agent.choose(s)
        candidates=[p,p-c*self.cap,p+c*self.cap]
        candidates.extend(c*math.exp(horizon*math.log(v/c)/h) for v,h in zip(prices,horizons))
        if len(candidates)!=self.agent.actions: raise ValueError('Expert count mismatch')
        chosen=max(c*1e-6,candidates[a]); row.update(rl_state=s,rl_action=a,rl_baseline=p,rl_prediction=chosen)
        row['predicted']=chosen
        if logger: logger.info('RL forecast | target %s | action %s | baseline %.2f | adjusted %.2f | adjustment %+.2f | updates %d',row.get('target_utc'),self.action_name(a),p,chosen,chosen-p,self.agent.updates)
        return row
    @staticmethod
    def action_name(a): return ('baseline','down','up')[a] if a<3 else f'expert_{a-2}'
    def mature(self,row,actual,logger=None):
        if 'rl_action' in row:
            reward=(abs(row['rl_baseline']-actual)-abs(row['rl_prediction']-actual))/row['current']*1000
            reward=float(np.clip(reward,-10,10))
            self.agent.update(row['rl_state'],row['rl_action'],reward)
            if logger: logger.info('RL reward | target %s | action %s | actual %.2f | reward %+.6f | cumulative reward %+.6f (since update %d) | updates %d',row.get('target_utc'),self.action_name(row['rl_action']),actual,reward,self.agent.cumulative_reward,self.agent.reward_start_update,self.agent.updates)
