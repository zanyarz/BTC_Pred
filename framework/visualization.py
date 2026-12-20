"""Target-aligned offline forecast plots; no live or calibrated claims."""
import numpy as np
import pandas as pd


def plot_forecasts(frame, report, path, horizon=1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from datetime import timezone
    tail=frame.tail(300)
    fig, ax=plt.subplots(figsize=(13,5))
    ax.plot(tail.target_utc,tail.actual,label='Actual close')
    ax.plot(tail.target_utc,tail.predicted,label='Forecast',alpha=.85)
    ax.plot(tail.target_utc,tail.persistence,label='Persistence',alpha=.65,linestyle='--')
    ax.set(title=f'BTC/USD | +{horizon} min | last {len(tail)} forecasts',ylabel='USD',xlabel='Target time (UTC)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M',tz=timezone.utc)); ax.legend(); ax.grid(alpha=.25)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(path/'forecast_prices.png',dpi=150); plt.close(fig)
    a=frame.actual.to_numpy(); p=frame.predicted.to_numpy(); c=frame.current.to_numpy(); n=len(a)
    e=np.abs(p-a); b=np.abs(c-a); r=a/c-1; q=p/c-1
    rolling=pd.DataFrame({'model':e,'persistence':b}).rolling(60,min_periods=60).mean()
    fig, axes=plt.subplots(3,2,figsize=(14,11)); ax=axes.ravel()
    ax[0].plot(frame.target_utc,np.cumsum(e)/np.arange(1,n+1),label='Model'); ax[0].plot(frame.target_utc,np.cumsum(b)/np.arange(1,n+1),label='Persistence'); ax[0].set_title('Cumulative MAE (USD)'); ax[0].legend()
    ax[1].plot(frame.target_utc,rolling.model,label='Model'); ax[1].plot(frame.target_utc,rolling.persistence,label='Persistence'); ax[1].set_title('Rolling MAE (60 matured forecasts)'); ax[1].legend()
    ax[2].plot(tail.target_utc,(tail.actual/tail.current-1)*100,label='Actual'); ax[2].plot(tail.target_utc,(tail.predicted/tail.current-1)*100,label='Forecast'); ax[2].set_title('Recent returns (%)'); ax[2].legend()
    ax[3].scatter(r*100,q*100,s=3,alpha=.2); ax[3].set(xlabel='Actual return (%)',ylabel='Predicted return (%)',title='Return relationship')
    lags=report['lead_lag']; ax[4].plot([int(k) for k in lags],[np.nan if v is None else v for v in lags.values()],marker='o'); ax[4].axvline(0,linestyle='--'); ax[4].set(title='Exploratory return lead/lag',xlabel='Lag (rows; positive = forecast leads)',ylabel='Correlation')
    ax[5].axis('off'); ci=report['mae_advantage_ci95']; fmt=lambda v:'N/A' if v is None else f'{v:.6f}'
    lines=[f"Samples: {n:,}",f"Model MAE: {report['mae']:.6f}",f"Persistence MAE: {report['persistence_mae']:.6f}",f"Direction: {report['direction_accuracy']:.2%}",f"Majority: {report['majority_accuracy']:.2%}",f"Return correlation: {fmt(report['return_pearson'])}",f"Amplitude ratio: {fmt(report['return_amplitude_ratio'])}",f"Signed bias: {report['price_bias']:.6f}",f"MAE advantage CI: [{ci[0]:.6f}, {ci[1]:.6f}]",'Offline evaluation; not live performance']
    ax[5].text(.02,.98,'\n'.join(lines),va='top',family='monospace',transform=ax[5].transAxes)
    for i in (0,1,2):
        ax[i].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M',tz=timezone.utc)); ax[i].tick_params(axis='x',labelrotation=25)
    for i in range(5): ax[i].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path/'forecast_analytics.png',dpi=150); plt.close(fig)
    pd.DataFrame({'target_utc':frame.target_utc,'actual_return':r,'predicted_return':q,'signed_error':p-a,'absolute_error':e,'persistence_absolute_error':b,'cumulative_mae':np.cumsum(e)/np.arange(1,n+1),'cumulative_persistence_mae':np.cumsum(b)/np.arange(1,n+1),'rolling_mae_60':rolling.model,'rolling_persistence_mae_60':rolling.persistence}).to_csv(path/'forecast_diagnostics.csv',index=False)
