"""Causal forecasting windows; legacy single observations retain their rank."""
import numpy as np


def lookback(cfg):
    return getattr(cfg, 'lookback', 1)


def input_shape(width, cfg):
    n = lookback(cfg)
    return (width,) if n == 1 else (n, width)


def warmup(cfg):
    return 300 + lookback(cfg) - 1


def valid_ends(x, cfg):
    n = lookback(cfg)
    valid = np.isfinite(x).all(axis=1)
    if n == 1:
        return valid
    counts = np.r_[0, np.cumsum(~valid, dtype=np.int64)]
    result = np.zeros(len(x), dtype=bool)
    if len(x) >= n:
        result[n-1:] = counts[n:] == counts[:-n]
    return result


def windows(x, ends, cfg):
    n = lookback(cfg)
    ends = np.asarray(ends, dtype=int)
    if n == 1:
        return x[ends]
    if np.any(ends < n-1) or np.any(ends >= len(x)):
        raise ValueError('Insufficient causal forecasting history')
    if not len(ends):
        return np.empty((0, n, x.shape[-1]), dtype=x.dtype)
    view = np.lib.stride_tricks.sliding_window_view(x, n, axis=0).swapaxes(1, 2)
    return view[ends-n+1]


def latest(features, cfg, meta):
    if list(features.columns) != meta['features']:
        raise ValueError('Feature mismatch')
    n = lookback(cfg)
    if len(features) < n:
        raise ValueError('Insufficient causal forecasting history')
    x = (features.iloc[-n:].to_numpy() - meta['center']) / np.asarray(meta['scale'])
    if not np.isfinite(x).all():
        raise ValueError('Invalid live features')
    return x[-1] if n == 1 else x
