"""Sequential validation-only experiments on one pinned dataset."""
import itertools
import subprocess
import sys
from pathlib import Path
import pandas as pd
from framework.registry import read, digest


def grid(features, normalizations, seeds):
    if not features or not normalizations or not seeds: raise ValueError('Empty suite grid')
    return list(itertools.product(dict.fromkeys(features),dict.fromkeys(normalizations),dict.fromkeys(seeds)))


def compare(rows):
    if not rows: return pd.DataFrame()
    frame=pd.DataFrame(rows)
    if frame[['samples','first_issue','last_target','persistence_mae']].nunique().max()!=1:
        raise ValueError('Validation samples or baseline differ; comparison rejected')
    return frame.sort_values('mae',kind='stable')


def run_suite(args, cfg, run):
    cases=grid(args.suite_features,args.suite_normalizations,args.suite_seeds or [cfg.seed])
    source=cfg.data_path.resolve(); sha=digest(source)
    run.save('suite_plan.json',{'dataset':str(source),'sha256':sha,'cases':cases,'split':'validation','epochs':cfg.epochs,'calibrate':args.suite_calibrate})
    rows=[]
    root=Path(args.experiment_dir).resolve()
    script=Path(__file__).resolve().parents[1]/'main.py'
    def invoke(flags):
        before=set(root.iterdir())
        subprocess.run([sys.executable,str(script),*flags],check=True)
        new=[p for p in set(root.iterdir())-before if (p/'status.json').exists() and read(p/'status.json')['status']=='completed']
        if len(new)!=1: raise RuntimeError('Expected one completed child experiment; avoid concurrent runs')
        if read(new[0]/'data_source.json')['sha256']!=sha: raise RuntimeError('Dataset changed')
        return new[0]
    for f,n,s in cases:
        common=['--config',getattr(args,'config','main'),'--heads',str(cfg.heads),'--key-dim',str(cfg.key_dim),'--blocks',str(cfg.blocks),'--ff-dim',str(cfg.ff_dim),'--train-fraction',str(cfg.train_fraction),'--validation-fraction',str(cfg.validation_fraction),'--model',cfg.model,'--activation',cfg.activation,'--activation-res',cfg.activation_res,'--data',str(source),'--experiment-dir',str(root),'--days',str(args.days),'--features',f,'--normalization',n,'--target',cfg.target,'--horizon',str(cfg.horizon),'--seed',str(s),'--epochs',str(cfg.epochs),'--batch-size',str(cfg.batch_size),'--patience',str(cfg.patience),'--learning-rate',str(cfg.learning_rate),'--shuffle' if cfg.shuffle else '--no-shuffle']
        for key in ('loss', 'optimizer', 'weight_decay', 'clipnorm', 'lr_scheduler', 'lr_patience', 'lr_factor', 'min_lr', 'warmup_epochs'):
            common.extend(["--"+key.replace("_","-"),str(getattr(cfg,key))])
        run.logger.info('Suite case %s %s seed=%s',f,n,s)
        label = getattr(args, 'exp_name', None)
        if label and label.strip(): common += ['--exp-name', label]
        model=invoke(common+['--from-scratch'])
        ev=invoke(common+['--evaluate','validation','--model-id',model.name]+(['--calibrate','--calibration-window',str(args.calibration_window),'--calibration-minimum',str(args.calibration_minimum)] if args.suite_calibrate else []))
        m=read(ev/'evaluation.json'); p=read(model/'partitions.json')['validation']
        row={'features':f,'normalization':n,'seed':s,'model_id':model.name,'evaluation_id':ev.name,'first_issue':p['first_issue'],'last_target':p['last_target'],**{k:m[k] for k in ('samples','mae','persistence_mae','mae_improvement_percent','direction_accuracy','return_pearson','return_amplitude_ratio')}}
        if args.suite_calibrate:
            c=read(ev/'calibration.json')['metrics']; row.update(bias_mae=c['bias']['mae'],affine_mae=c['affine']['mae'])
        rows.append(row); run.save('suite_progress.json',rows)
    frame=compare(rows); frame.to_csv(run.path/'suite_results.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=[f'{r.features}/{r.normalization}/{r.seed}' for r in frame.itertuples()]
    fig,ax=plt.subplots(figsize=(11,max(4,len(rows)*.45))); ax.barh(labels,frame.mae); ax.axvline(frame.persistence_mae.iloc[0],label='Persistence',linestyle='--'); ax.set_xlabel('Validation MAE (USD)'); ax.invert_yaxis(); ax.legend(); fig.tight_layout(); fig.savefig(run.path/'suite_comparison.png',dpi=150); plt.close(fig)
