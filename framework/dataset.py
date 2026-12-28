from dataclasses import dataclass
import numpy as np
from framework.features import make_features
from framework.forecast_context import lookback, valid_ends, windows

@dataclass
class Partition:
    X: np.ndarray
    y: np.ndarray
    current: np.ndarray
    future: np.ndarray
    issue_time: np.ndarray
    target_time: np.ndarray


def reconstruct(current, y, target):
    if target=='absolute': return y
    if target=='difference': return current+y
    if target=='return': return current*(1+y)
    if target=='log_return': return current*np.exp(y)
    raise ValueError('Unknown target')


def price_output(raw):
    raw = np.asarray(raw)
    return raw[..., 0] if raw.ndim >= 2 else raw


def scale_targets(y, scaling):
    y = np.asarray(y, dtype='float64')
    if 'volume_scale' in scaling:
        return ((y - [scaling['center'], scaling['volume_center']]) /
                [scaling['scale'], scaling['volume_scale']]).astype('float32')
    return ((y - scaling['center']) / scaling['scale']).astype('float32')


def prepare_dataset(df,cfg,saved=None):
    h=cfg.horizon; n=len(df)
    if not np.all(np.diff(df.Timestamp.to_numpy())==60): raise ValueError('Irregular timestamps')
    f=make_features(df,cfg.feature_set); x=f.to_numpy(dtype=np.float64)
    c=df.Close.to_numpy(); ts=df.Timestamp.to_numpy(); a=int(n*cfg.train_fraction); b=int(n*(cfg.train_fraction+cfg.validation_fraction))
    if h>=n: raise ValueError('Horizon exceeds data')
    now=c[:-h]; future=c[h:]
    targets={'absolute':lambda:future,'difference':lambda:future-now,'return':lambda:future/now-1,'log_return':lambda:np.log(future/now)}
    y=targets[cfg.target](); valid=valid_ends(x[:-h],cfg)&np.isfinite(y)
    if cfg.loss == 'cvpsl':
        volume = df.Volume.to_numpy()[h:]
        valid &= np.isfinite(volume) & (volume >= 0)
        y = np.column_stack((y, volume))
    idx=np.arange(n-h)
    groups=[idx[valid&(idx>=lo)&(idx+h<hi)] for lo,hi in [(0,a),(a,b),(b,n)]]
    if any(len(g)==0 for g in groups): raise ValueError('Empty partition; increase history or reduce horizon')
    train=x[groups[0]]
    if cfg.normalization=='standard': center=train.mean(axis=0); scale=train.std(axis=0)
    elif cfg.normalization=='robust': center=np.median(train,axis=0); scale=np.percentile(train,75,axis=0)-np.percentile(train,25,axis=0)
    else: center=np.zeros(x.shape[1]); scale=np.ones(x.shape[1])
    scale=np.where(scale>1e-12,scale,1.)
    if saved is not None:
        if saved["features"] != list(f.columns): raise ValueError("Saved feature order mismatch")
        center=np.asarray(saved["center"],dtype=float); scale=np.asarray(saved["scale"],dtype=float)
    if saved is not None and saved.get("lookback",1)!=lookback(cfg): raise ValueError("Saved lookback mismatch")
    normalized=((x-center)/scale).astype("float32") if lookback(cfg)>1 else None
    parts={}
    for name,g in zip(('train','validation','test'),groups):
        parts[name]=Partition(windows(normalized,g,cfg) if normalized is not None else ((x[g]-center)/scale).astype("float32"),y[g].astype('float32'),c[g],c[g+h],ts[g]+60,ts[g+h]+60)
    return parts,{'features':list(f.columns),'center':center.tolist(),'scale':scale.tolist(),'target':cfg.target,'normalization':cfg.normalization,'horizon':h,'lookback':lookback(cfg),'timestamp_convention':'candle opening timestamp; available 60 seconds later'}
