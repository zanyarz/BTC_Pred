"""Serializable multiplicative LR controller, independent of TensorFlow."""
import math
from framework.rl_agent import Agent

FACTORS = (0.25, 0.5, 1/1.2, 1., 1.2, 2., 4.)

class ReinforcementLR:
    def __init__(self, base, minimum, maximum, factors=FACTORS, seed=42,
                 alpha=.1, epsilon=.1, state=None):
        self.factors = tuple(float(x) for x in factors)
        if (len(self.factors)<2 or len(set(self.factors))!=len(self.factors)
            or any(not math.isfinite(x) or x<=0 for x in self.factors)
            or 1. not in self.factors or not 0<minimum<=base<=maximum<math.inf):
            raise ValueError('Invalid reinforcement LR settings')
        self.bounds = [float(minimum),float(maximum)]
        self.base = float(base)
        self.agent = Agent(len(self.factors),seed,alpha,epsilon,state=state['agent'] if state else None)
        self.previous = None; self.pending = None
        if state:
            if state['factors']!=list(self.factors) or state['bounds']!=self.bounds or state['base']!=self.base:
                raise ValueError('Reinforcement LR recovery settings mismatch')
            self.previous=state['previous']; self.pending=state['pending']

    def step(self, metric, lr):
        """Lower-is-better metric from a completed, attributable training interval.

        Return the LR for the NEXT interval. First observation establishes baseline.
        """
        if not math.isfinite(metric) or metric<0 or not math.isfinite(lr) or lr<=0:
            raise ValueError('Invalid reinforcement LR observation')
        trend=0 if self.previous is None else (self.previous-metric)/max(abs(self.previous),1e-12)
        context=str((round(math.log(lr/self.base,1.2)), -1 if trend<-.01 else 1 if trend>.01 else 0))
        if self.pending is not None:
            s,a=self.pending
            self.agent.update(s,a,max(-1.,min(1.,trend)),context)
        # Prefer hold when Q values tie, without changing the existing Agent class.
        values=self.agent.values(context)
        if self.agent.rng.random()<self.agent.epsilon:
            action=int(self.agent.rng.integers(len(values)))
        else:
            hold=self.factors.index(1.)
            action=hold if values[hold]==max(values) else values.index(max(values))
        self.previous=float(metric); self.pending=[context,action]
        return min(self.bounds[1],max(self.bounds[0],lr*self.factors[action]))

    def dump(self):
        return dict(factors=list(self.factors),bounds=self.bounds,base=self.base,
                    previous=self.previous,pending=self.pending,agent=self.agent.dump())
