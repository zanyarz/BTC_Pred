"""Causal rolling return calibration; only matured forecasts enter the fit."""
from collections import deque
import numpy as np


def calibrate(issue, target, current, actual, predicted, window=60, minimum=12):
    issue,target,current,actual,predicted = [np.asarray(x).reshape(-1) for x in (issue,target,current,actual,predicted)]
    n=len(issue)
    if not n or any(len(x)!=n for x in (target,current,actual,predicted)) or not all(np.isfinite(x).all() for x in (issue,target,current,actual,predicted)) or any((x<=0).any() for x in (current,actual,predicted)) or (target<=issue).any() or (np.diff(issue)<=0).any() or (np.diff(target)<=0).any() or not 2<=minimum<=window:
        raise ValueError('Invalid calibration inputs')
    x=predicted/current-1; y=actual/current-1
    history=deque(maxlen=window); j=0
    bias=np.zeros(n); alpha=np.ones(n); intercept=np.zeros(n); count=np.zeros(n,dtype=int)
    for i in range(n):
        while j<i and target[j]<=issue[i]:
            history.append((x[j],y[j])); j+=1
        count[i]=len(history)
        if count[i]>=minimum:
            a,b=np.asarray(history).T
            bias[i]=np.mean(b-a)
            # Shrink slope toward zero with a variance-relative ridge penalty.
            ac=a-a.mean(); bc=b-b.mean(); var=np.mean(ac*ac)
            alpha[i]=np.clip(np.mean(ac*bc)/(var+0.1*np.var(b)+1e-16),0,2)
            intercept[i]=b.mean()-alpha[i]*a.mean()
    return {'bias_corrected':current*(1+np.maximum(x+bias,-.999999)), 'affine_corrected':current*(1+np.maximum(intercept+alpha*x,-.999999)), 'bias_return':bias,'alpha':alpha,'intercept':intercept,'matured_count':count}


def evaluate_calibration(frame, cfg, run, window=60, minimum=12):
    from framework.evaluator import metrics
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=frame.current.to_numpy(); a=frame.actual.to_numpy(); p=frame.predicted.to_numpy()
    result=calibrate(frame.issue_utc.astype('int64').to_numpy(),frame.target_utc.astype('int64').to_numpy(),c,a,p,window,minimum)
    out=frame.copy()
    for k,v in result.items(): out[k]=v
    out.to_csv(run.path/'calibration_predictions.csv',index=False)
    reports={k:metrics(c,a,v,cfg.horizon,cfg.seed) for k,v in [('raw',p),('bias',result['bias_corrected']),('affine',result['affine_corrected'])]}
    run.save('calibration.json',{'window':window,'minimum':minimum,'slope_bounds':[0,2],'ridge_relative_actual_variance':.1,'warmup':'raw forecast','maturity_rule':'target <= issue','metrics':reports})
    fig,ax=plt.subplots(3,1,figsize=(13,10)); tail=out.tail(300)
    for k in ('actual','predicted','persistence','bias_corrected','affine_corrected'): ax[0].plot(tail.target_utc,tail[k],label=k,alpha=.8)
    ax[0].legend(); ax[0].set_title('Target-aligned prices (USD)')
    for k in ('predicted','persistence','bias_corrected','affine_corrected'):
        ax[1].plot(out.target_utc,np.cumsum(np.abs(out[k]-a))/np.arange(1,len(a)+1),label=k)
    ax[1].legend(); ax[1].set_title('Cumulative MAE (USD)')
    ax[2].plot(out.issue_utc,out.alpha,label='Affine slope'); ax[2].legend(); ax[2].set_title('Causal slope over time')
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(run.path/'calibration.png',dpi=150); plt.close(fig)
    for k,r in reports.items(): run.logger.info('Calibration %s | MAE %.6f | persistence %.6f | direction %.4f',k,r['mae'],r['persistence_mae'],r['direction_accuracy'])
