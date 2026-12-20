"""Unified offline dashboard, with optional interactive display after logging."""
import json
import numpy as np
import pandas as pd


def build_dashboard(path):
    import matplotlib.pyplot as plt
    calibrated=(path/'calibration_predictions.csv').exists()
    f=pd.read_csv(path/('calibration_predictions.csv' if calibrated else 'predictions.csv'),parse_dates=['issue_utc','target_utc'])
    reports=json.loads((path/'calibration.json').read_text())['metrics'] if calibrated else {'raw':json.loads((path/'evaluation.json').read_text())}
    series={'Raw':'predicted','Persistence':'persistence'}
    if calibrated: series.update({'Bias':'bias_corrected','Affine':'affine_corrected'})
    fig=plt.figure(figsize=(15,10),layout='constrained'); gs=fig.add_gridspec(4,2,height_ratios=[1.4,1,1,1])
    axes=[fig.add_subplot(gs[0,:])]+[fig.add_subplot(gs[i,j]) for i in range(1,4) for j in range(2)]
    tail=f.tail(300); t=f.target_utc; n=np.arange(1,len(f)+1)
    axes[0].plot(tail.target_utc,tail.actual,label='Actual',color='black')
    axes[3].plot(tail.target_utc,100*(tail.actual/tail.current-1),label='Actual',color='black')
    for label,col in series.items():
        axes[0].plot(tail.target_utc,tail[col],label=label)
        e=np.abs(f[col]-f.actual)
        axes[1].plot(t,e.cumsum()/n,label=label)
        axes[2].plot(t,e.rolling(60,min_periods=60).mean(),label=label)
        axes[3].plot(tail.target_utc,100*(tail[col]/tail.current-1),label=label)
    for label,r in reports.items():
        lags=sorted((int(k),v) for k,v in r['lead_lag'].items()); axes[4].plot([k for k,v in lags],[np.nan if v is None else v for k,v in lags],label=label)
    axes[4].axvline(0,color='gray',linestyle='--')
    if calibrated:
        axes[5].plot(f.issue_utc,f.alpha,label='Slope'); twin=axes[5].twinx(); twin.plot(f.issue_utc,10000*f.bias_return,label='Bias',color='tab:orange'); twin.plot(f.issue_utc,10000*f.intercept,label='Intercept',color='tab:green'); twin.set_ylabel('Return (bps)'); twin.legend(loc='upper right'); axes[5].legend(loc='upper left')
    else:
        axes[5].scatter(100*(f.actual/f.current-1),100*(f.predicted/f.current-1),s=3,alpha=.2); axes[5].set(xlabel='Actual (%)',ylabel='Predicted (%)')
    titles=['Target-aligned prices (USD)','Cumulative MAE (USD)','Rolling MAE (60 forecasts)','Recent returns (%)','Return lead-lag (rows)','Calibration coefficients' if calibrated else 'Return scatter']
    for ax,title in zip(axes,titles): ax.set_title(title); ax.grid(alpha=.2)
    for ax in axes[:5]: ax.legend(fontsize=8)
    for ax in axes[:4]+([axes[5]] if calibrated else []): ax.tick_params(axis='x',labelrotation=20)
    axes[6].axis('off'); lines=[f'Samples: {len(f):,}',f"Persistence MAE: {reports['raw']['persistence_mae']:.4f}"]
    for label,r in reports.items():
        corr=r['return_pearson']; lines.append(f"{label}: MAE {r['mae']:.4f} | direction {r['direction_accuracy']:.2%} | corr {corr:.3f}" if corr is not None else f"{label}: MAE {r['mae']:.4f} | direction {r['direction_accuracy']:.2%} | corr N/A")
    axes[6].text(0,.95,'\n'.join(lines),va='top',fontsize=10,transform=axes[6].transAxes); fig.suptitle('BTC/USD — Offline forecast dashboard (UTC)')
    return fig


def save_dashboard(path):
    import matplotlib.pyplot as plt
    fig=build_dashboard(path); fig.savefig(path/'dashboard.png',dpi=140); plt.close(fig)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(); p.add_argument('path',type=Path); args=p.parse_args()
    import matplotlib.pyplot as plt
    build_dashboard(args.path); plt.show(block=True)
