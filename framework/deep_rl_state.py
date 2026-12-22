"""Causal observation windows shared by offline and online DQN."""
import numpy as np


def lookback(cfg):
    return 1 if cfg['model'] == 'dqn_dense' else cfg.get('lookback', 16)


def state_shape(width, cfg):
    n = lookback(cfg)
    return (width,) if cfg['model'] == 'dqn_dense' else (n, width)


def make_state(history, position, cfg):
    n = lookback(cfg)
    x = np.asarray(history, dtype=np.float32)[-n:]
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise ValueError('Insufficient or invalid causal DQN observations')
    # Position is the current account context, not a historical position series.
    state = np.column_stack((x, np.full(n, position, dtype=np.float32)))
    return state[-1] if cfg['model'] == 'dqn_dense' else state
