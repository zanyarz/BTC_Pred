"""Independent Deep RL architecture registry and configuration."""
from framework.device import device_call, device_scope, on_device
from pathlib import Path
import math
import yaml
from framework.architecture_registry import list_models, get_builder

from dataclasses import dataclass, field, asdict

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs/deep_rl'


@dataclass(frozen=True)
class DeepRLConfig:
    model: str = 'dqn_dense'
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    lookback: int = 16
    heads: int = 4
    key_dim: int = 16
    blocks: int = 1
    activation_res: str = 'relu'
    activation: str = 'relu'
    optimizer: str = 'adamw'
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    clipnorm: float = 1.0
    batch_size: int = 64
    loss: str = 'huber'
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10000
    replay_capacity: int = 50000
    replay_warmup: int = 64
    target_update_interval: int = 100
    train_interval: int = 1
    episodes: int = 20
    double_dqn: bool = True
    seed: int = 42


def load_rl_config(name='dqn01', overrides=None):
    path=Path(name)
    if not path.is_file(): path=CONFIG_DIR/(name+'.yaml')
    cfg=asdict(DeepRLConfig())
    raw=yaml.safe_load(path.read_text())
    if not isinstance(raw,dict) or set(raw)-set(cfg): raise ValueError('Unknown Deep RL configuration fields')
    cfg.update(raw); cfg.update(overrides or {})
    if cfg['model'] not in list_models(deep_rl=True) or cfg['optimizer'] not in ('adam','adamw') or cfg['loss'] not in ('huber','mse','mae'): raise ValueError('Unsupported Deep RL model, optimizer or loss')
    for k in ('lookback','heads','key_dim','blocks','batch_size','replay_capacity','replay_warmup','target_update_interval','train_interval','episodes','epsilon_decay_steps'):
        if type(cfg[k]) is not int or cfg[k]<1: raise ValueError(f'Invalid {k}')
    if not isinstance(cfg['hidden_dims'],list) or not cfg['hidden_dims'] or any(type(x) is not int or x<1 for x in cfg['hidden_dims']): raise ValueError('Invalid hidden_dims')
    if not all(math.isfinite(cfg[k]) for k in ('gamma','epsilon_start','epsilon_end','learning_rate','weight_decay','clipnorm')) or not 0<=cfg['gamma']<=1 or not 0<=cfg['epsilon_end']<=cfg['epsilon_start']<=1 or cfg['learning_rate']<=0 or min(cfg['weight_decay'],cfg['clipnorm'])<0: raise ValueError('Invalid Deep RL numeric settings')
    if not cfg['batch_size']<=cfg['replay_warmup']<=cfg['replay_capacity']: raise ValueError('Invalid replay sizes')
    return cfg

@on_device('Deep RL construction')
def build_model(width,cfg):
    from tensorflow import keras
    model=get_builder(cfg['model'], deep_rl=True)(width,cfg)
    if model.output_shape != (None, 3):
        raise ValueError('Deep RL architecture must output three action values')
    kw=dict(learning_rate=cfg['learning_rate'],clipnorm=cfg['clipnorm'] or None)
    opt=keras.optimizers.AdamW(weight_decay=cfg['weight_decay'],**kw) if cfg['optimizer']=='adamw' else keras.optimizers.Adam(**kw)
    model.compile(optimizer=opt,loss=cfg['loss'])
    return model
