"""Online LR policies, independent of offline callback lifecycle."""
import math

DEFAULTS = dict(online_lr_scheduler='constant', online_lr_cycle=60,
                online_min_lr_ratio=0.1, online_lr_window=60,
                online_lr_patience=3, online_lr_factor=0.5,
                online_lr_threshold=0.05, online_max_lr_ratio=2.0)
CHOICES = ('constant', 'cosine_restart', 'plateau', 'adaptive', 'reinforcement')

def options(args):
    return {k:getattr(args,k,v) for k,v in DEFAULTS.items()}

def validate(o):
    if o['online_lr_scheduler'] not in CHOICES: raise ValueError('Invalid online LR scheduler')
    for k in ('online_lr_cycle','online_lr_window','online_lr_patience'):
        if not isinstance(o[k],int) or o[k]<1: raise ValueError(f'{k} must be a positive integer')
    for k in ('online_min_lr_ratio','online_lr_factor','online_lr_threshold','online_max_lr_ratio'):
        if not math.isfinite(o[k]): raise ValueError(f'{k} must be finite')
    if not (0<o['online_min_lr_ratio']<=1 and 0<o['online_lr_factor']<1 and 0<=o['online_lr_threshold']<1 and o['online_max_lr_ratio']>=1):
        raise ValueError('Invalid online LR ratios, factor or threshold')

def initial(base):
    return dict(lr=base,updates=0,count=0,error=0.,baseline=0.,best=None,previous=None,bad=0)

def observe(totals, predicted, actual, current):
    if all(math.isfinite(v) for v in (predicted,actual,current)):
        totals[0]+=1; totals[1]+=abs(predicted-actual); totals[2]+=abs(current-actual)

def advance(s, totals, base, o):
    """Before a nonempty training generation; consume disjoint score blocks."""
    mode=o['online_lr_scheduler']; lo=base*o['online_min_lr_ratio']; hi=base*o['online_max_lr_ratio']
    if mode=='cosine_restart':
        phase=s['updates']%o['online_lr_cycle']/o['online_lr_cycle']
        s['lr']=lo+(base-lo)*(1+math.cos(math.pi*phase))/2
    elif mode in ('plateau','adaptive') and totals[0]-s['count']>=o['online_lr_window']:
        error=totals[1]-s['error']; baseline=totals[2]-s['baseline']
        s.update(count=totals[0],error=totals[1],baseline=totals[2])
        if baseline>0:
            metric=error/baseline; threshold=o['online_lr_threshold']; factor=o['online_lr_factor']
            if mode=='plateau':
                if s['best'] is None or metric<s['best']*(1-threshold): s.update(best=metric,bad=0)
                else:
                    s['bad']+=1
                    if s['bad']>=o['online_lr_patience']: s['lr']=max(lo,s['lr']*factor); s['bad']=0
            else:
                prev=s['previous']
                if prev is not None:
                    if metric>prev*(1+threshold): s['lr']=min(hi,s['lr']/factor)
                    elif metric<prev*(1-threshold): s['lr']=max(lo,s['lr']*factor)
                s['previous']=metric
    s['updates']+=1
    return s['lr']


def reinforcement_advance(s, totals, base, o, settings, generation):
    """Use only matured scores from forecasts issued under the current action.

    Keep training at the selected LR until enough attributable forecasts mature.
    The caller owns the per-optimizer score buckets and persists this state.
    """
    from framework.rl_lr_scheduler import ReinforcementLR
    start=s.get('rl_start_generation',0)
    count,error,baseline=(sum(v[i] for g,v in totals.items() if int(g)>=start) for i in range(3))
    if count>=o['online_lr_window'] and baseline>0:
        controller=ReinforcementLR(base,base*o['online_min_lr_ratio'],base*o['online_max_lr_ratio'],settings['factors'],settings['seed'],settings['alpha'],settings['epsilon'],s.get('reinforcement'))
        s['lr']=controller.step(error/baseline,s['lr'])
        s['reinforcement']=controller.dump()
        s['rl_start_generation']=generation
    s['updates']+=1
    return s['lr']
