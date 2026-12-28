"""Offline evaluation on an unchanged historical dataset."""
from framework.device import device_call, device_scope, on_device
import numpy as np
import pandas as pd
from framework.dataset import reconstruct, price_output


def metrics(current, actual, predicted, horizon=1, seed=42):
    current, actual, predicted = [np.asarray(x, dtype=float).reshape(-1) for x in (current, actual, predicted)]
    if not len(current) or not (len(current)==len(actual)==len(predicted)) or not all(np.isfinite(x).all() and (x>0).all() for x in (current,actual,predicted)):
        raise ValueError('Invalid evaluation prices')
    a=actual/current-1; p=predicted/current-1
    e=np.abs(predicted-actual); b=np.abs(current-actual)
    def corr(x,y):
        return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None
    labels=np.sign(a); guesses=np.sign(p)
    cm=np.array([[np.sum((labels==i)&(guesses==j)) for j in (-1,0,1)] for i in (-1,0,1)])
    counts=cm.sum(axis=1); active=counts>0
    # Paired circular moving-block bootstrap of MAE advantage, in dollars.
    d=b-e; n=len(d); block=min(n,max(60,horizon)); rng=np.random.default_rng(seed)
    sums=np.r_[0.,np.cumsum(np.r_[d,d])]; starts=rng.integers(0,n,size=(1000,(n+block-1)//block)); lengths=np.full(starts.shape[1],block); lengths[-1]=n-block*(len(lengths)-1)
    boot=(sums[starts+lengths]-sums[starts]).sum(axis=1)/n
    lags={str(k):corr(p[:n-k],a[k:]) if k>0 else corr(p[-k:],a[:n+k]) if k<0 else corr(p,a) for k in range(-min(10,n-1),min(10,n-1)+1)}
    return {'samples':n,'mae':float(e.mean()),'rmse':float(np.sqrt(np.mean((predicted-actual)**2))),'mape_percent':float(100*np.mean(e/actual)), 'persistence_mae':float(b.mean()),'persistence_rmse':float(np.sqrt(np.mean(b*b))), 'mae_improvement_percent':float(100*(1-e.mean()/b.mean())) if b.mean()>0 else None,'direction_accuracy':float(np.mean(labels==guesses)), 'majority_accuracy':float(counts.max()/n),'balanced_accuracy':float(np.mean(cm.diagonal()[active]/counts[active])), 'confusion_matrix':cm.tolist(),'direction_order':['down','flat','up'],'return_pearson':corr(p,a),'return_spearman':corr(pd.Series(p).rank(),pd.Series(a).rank()),'price_bias':float(np.mean(predicted-actual)),'return_amplitude_ratio':float(np.std(p)/np.std(a)) if np.std(a)>0 else None,'lead_lag':lags,'lag_convention':'positive lag compares prediction now with later actual return, in rows','mae_advantage_ci95':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_block_rows':block,'bootstrap_replicates':1000}


def evaluate(model, part, cfg, scaling, run, split):
    raw=device_call('forecast inference', model.predict, part.X,batch_size=cfg.batch_size,verbose=0)
    y=price_output(raw).astype('float64')*scaling['scale'] + scaling['center']
    pred=reconstruct(part.current,y,cfg.target)
    report=metrics(part.current,part.future,pred,cfg.horizon,cfg.seed)
    if 'volume_scale' in scaling:
        volume = np.asarray(raw)[:,1]*scaling['volume_scale']+scaling['volume_center']
        report['volume_mae'] = float(np.mean(np.abs(volume-part.y[:,1])))
    report['split']=split
    run.save('evaluation.json',report)
    frame=pd.DataFrame({'issue_utc':pd.to_datetime(part.issue_time,unit='s',utc=True),'target_utc':pd.to_datetime(part.target_time,unit='s',utc=True),'current':part.current,'actual':part.future,'predicted':pred,'persistence':part.current})
    frame.to_csv(run.path/'predictions.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(12,10))
    tail=frame.tail(300)
    for k in ('actual','predicted','persistence'): ax[0].plot(tail.target_utc,tail[k],label=k,alpha=.8)
    ax[0].legend(); ax[0].set_title('Last 300 forecasts (USD)')
    ax[1].scatter(part.future/part.current-1,pred/part.current-1,s=2,alpha=.2); ax[1].set(xlabel='Actual return',ylabel='Predicted return')
    ax[2].bar(['Model','Persistence'],[report['mae'],report['persistence_mae']]); ax[2].set_ylabel('MAE (USD)')
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(run.path/'evaluation.png',dpi=150); plt.close(fig)
    from framework.visualization import plot_forecasts
    plot_forecasts(frame, report, run.path, cfg.horizon)
    run.logger.info('Evaluation %s | MAE %.6f | persistence %.6f | direction %.4f',split,report['mae'],report['persistence_mae'],report['direction_accuracy'])
