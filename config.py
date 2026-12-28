from dataclasses import dataclass, field
from pathlib import Path
from framework.losses import LOSS_NAMES, FUSION_LOSS_NAMES

ROOT = Path(__file__).resolve().parent

MONITORS = ('val_mae', 'val_loss', 'val_price_mae')

ACTIVATIONS = ('gelu', 'relu', 'swish', 'leaky_relu', 'elu', 'tanh', 'sigmoid')

@dataclass(frozen=True)
class Config:
    data_path: Path = ROOT / 'data' / 'btcusd_1-min_data.csv'
    historical_days: int | None = 365
    horizon: int = 1
    lookback: int = 1
    train_fraction: float = .8
    validation_fraction: float = .1
    seed: int = 42
    heads: int = 12
    key_dim: int = 64
    blocks: int = 2
    ff_dim: int = 128
    activation: str = 'gelu'
    model: str = 'attention_residual_unified'
    learning_rate: float = .001
    optimizer: str = 'adam'
    weight_decay: float = 0.0
    clipnorm: float = 0.0
    lr_scheduler: str = 'none'
    rl_lr_factors: list = field(default_factory=lambda: [0.25, 0.5, 1/1.2, 1., 1.2, 2., 4.])
    rl_lr_max_ratio: float = 2.0
    rl_lr_alpha: float = .1
    rl_lr_epsilon: float = .1
    lr_patience: int = 10
    lr_factor: float = 0.5
    min_lr: float = 1e-6
    warmup_epochs: int = 0
    batch_size: int = 100
    epochs: int = 200
    patience: int = 50
    shuffle: bool = True
    target: str = 'absolute'
    feature_set: str = 'extended_price'
    normalization: str = 'standard'
    activation_res: str = 'relu'
    loss: str = 'mse'
    checkpoint_monitor: str = 'val_mae'
    early_stopping_monitor: str = 'val_mae'
    lr_monitor: str = 'val_mae'
    online_lr_scheduler: str = 'constant'
    online_lr_cycle: int = 60
    online_min_lr_ratio: float = 0.1
    online_lr_window: int = 60
    online_lr_patience: int = 3
    online_lr_factor: float = 0.5
    online_lr_threshold: float = 0.05
    online_max_lr_ratio: float = 2.0
    rl_alpha: float = .1
    rl_epsilon: float = .1
    rl_cap: float = .002
    rl_trade_minutes: int | None = None
    model_id: str | None = None
    ensemble_models: list | None = None
    ensemble_strategy: str | None = None
    ensemble_method: str | None = None
    online_scope: str | None = None
    rl_config: str | None = None
    deep_input_mode: str | None = None
    fusion_loss: str = 'mse'
    analytics_dashboard: bool = False
    live_price_provider: str = 'Coinbase'
    online_method: str = 'incremental'
    online_learning_rate: float = 1e-5
    online_interval: int | None = None
    online_days: int | None = None
    calibration_window: int = 60
    calibration_minimum: int = 12
    live_limit: int = 0
    buffer_minutes: int = 10
    no_live_plot: bool = False
    live_poll_seconds: int = 5
    candle_grace_seconds: int = 5
    trading_feature_warmup: int = 300
    trading_train_fraction: float = .8
    rl_gamma: float = .95
    rl_state_threshold: float = .001
    fusion_epochs: int = 100
    fusion_batch_size: int = 32
    fusion_patience: int = 10
    rl_episodes: int = 20
    rl_fee_bps: float = 5.
    rl_slippage_bps: float = 2.
    rl_funding_bps: float = 1.
    rl_drawdown_limit: float = .1
    def __post_init__(self):
        import math
        if self.rl_trade_minutes is not None and (type(self.rl_trade_minutes) is not int or self.rl_trade_minutes < 1): raise ValueError('Invalid trading interval')
        if any(type(v) is not int or v < 1 for v in (self.live_poll_seconds,self.trading_feature_warmup,self.fusion_epochs,self.fusion_batch_size)) or not 0 <= self.candle_grace_seconds < 60 or self.fusion_patience < 0: raise ValueError('Invalid timing or fusion settings')
        if not 0 < self.trading_train_fraction < 1 or not 0 <= self.rl_gamma <= 1 or not math.isfinite(self.rl_state_threshold) or self.rl_state_threshold < 0: raise ValueError('Invalid trading or RL settings')
        if self.fusion_loss not in FUSION_LOSS_NAMES: raise ValueError('Invalid fusion loss')
        for key, choices in {'ensemble_strategy':('architectural','temporal','hybrid'),'ensemble_method':('mean','learned'),'online_scope':('experts','fusion','both'),'deep_input_mode':('market','forecast','hybrid'),'online_method':('incremental','epoch')}.items():
            value=getattr(self,key)
            if value is not None and value not in choices: raise ValueError(f'Invalid {key}')
        if self.ensemble_models is not None and (not self.ensemble_models or any(not isinstance(x,str) or not x.strip() for x in self.ensemble_models)): raise ValueError('Invalid ensemble_models')
        from framework.online_scheduler import options, validate
        validate(options(self))
        import math
        from framework.rl_lr_scheduler import ReinforcementLR
        ReinforcementLR(self.learning_rate, min(self.min_lr,self.learning_rate), self.learning_rate*self.rl_lr_max_ratio, self.rl_lr_factors, self.seed, self.rl_lr_alpha, self.rl_lr_epsilon)
        if any(m not in MONITORS for m in (self.checkpoint_monitor, self.early_stopping_monitor, self.lr_monitor)):
            raise ValueError('Unsupported checkpoint or early stopping monitor')
        if self.loss not in LOSS_NAMES:
            raise ValueError(f'Unsupported loss: {self.loss}')
        if any(type(v) is not int or v < 1 for v in (self.heads, self.key_dim, self.blocks, self.ff_dim, self.lookback)):
            raise ValueError("Architecture dimensions and blocks must be positive integers")
        if self.optimizer not in ('adam', 'adamw') or self.lr_scheduler not in ('none', 'plateau', 'cosine', 'reinforcement'):
            raise ValueError('Invalid optimizer or scheduler')
        if not all(math.isfinite(v) for v in (self.weight_decay,self.clipnorm,self.lr_factor,self.min_lr)) or min(self.weight_decay,self.clipnorm)<0 or not 0<self.lr_factor<1 or not 0<self.min_lr or self.lr_patience<1 or not 0<=self.warmup_epochs:
            raise ValueError('Invalid optimization settings')
        if self.optimizer=='adam' and self.weight_decay:
            raise ValueError('Weight decay requires adamw')
        if self.lr_scheduler!='none' and self.min_lr>self.learning_rate:
            raise ValueError('min_lr exceeds learning_rate')
        if self.activation_res not in ACTIVATIONS:
            raise ValueError(f'Unsupported residual activation: {self.activation_res}')
        if self.activation not in ACTIVATIONS:
            raise ValueError(f'Unsupported activation: {self.activation}')
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 0 or not 0 < self.learning_rate < float('inf'):
            raise ValueError('Invalid training parameters')
        if self.feature_set not in ('basic','relative','extended','relative_price','extended_price') or self.normalization not in ('none','standard','robust') or self.target not in ('absolute','difference','return','log_return'):
            raise ValueError('Invalid feature set, normalization or target')
        if self.historical_days is not None and self.historical_days < 1:
            raise ValueError('historical_days must be positive or None')
        if self.horizon < 1 or not (0 < self.train_fraction < 1 and 0 < self.validation_fraction < 1 and self.train_fraction + self.validation_fraction < 1):
            raise ValueError('Invalid horizon or split fractions')


    def validate_fresh_training(self):
        if self.warmup_epochs >= self.epochs:
            raise ValueError("Fresh training requires warmup_epochs < epochs")
        return self

# YAML profiles are resolved explicitly; Config() remains a stable legacy fallback.
CONFIG_DIR = ROOT / 'configs'
CLI_FIELDS = {'historical_days': 'days', 'feature_set': 'features', 'data_path': 'data'}

def list_configs():
    return sorted(p.stem for p in CONFIG_DIR.glob('*.yaml') if p.is_file())

def _resolve_config(name, chain=()):
    import re
    import yaml

    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Expected a configuration name, not a path')

    if name in chain:
        raise ValueError(
            'Circular configuration inheritance: '
            + ' -> '.join((*chain, name))
        )

    path = CONFIG_DIR / (name + '.yaml')

    if not path.is_file():
        raise ValueError(f'Configuration not found: {name}')

    raw = path.read_text(encoding='utf-8')

    try:
        values = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {name}: {exc}") from exc

    if not isinstance(values, dict):
        raise ValueError('Configuration must be a YAML mapping')

    if 'extends' not in values:
        return values, raw

    parent = values.pop('extends')

    inherited, _ = _resolve_config(
        parent,
        (*chain, name)
    )

    merged = {**inherited, **values}

    return merged, yaml.safe_dump(
        merged,
        sort_keys=False
    )


def load_config(name='main'):
    from dataclasses import asdict

    values, raw = _resolve_config(name)
    defaults = asdict(Config())
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f'Unknown configuration fields: {unknown}')
    for key, value in values.items():
        default = defaults[key]
        if key == 'data_path':
            if not isinstance(value, str) or not value.strip():
                raise ValueError('data_path must be a nonempty string')
            value = ROOT / Path(value).expanduser()
        elif default is None:
            expected = int if key in ('rl_trade_minutes','online_interval','online_days') else list if key=='ensemble_models' else str
            if value is not None and type(value) is not expected: raise ValueError(f'{key}: expected {expected.__name__}')
        elif key == 'historical_days' and value is None:
            pass
        elif type(default) is float:
            if type(value) not in (int, float): raise ValueError(f'{key}: expected number')
            value = float(value)
        elif type(value) is not type(default):
            raise ValueError(f'{key}: expected {type(default).__name__}')
        defaults[key] = value
    cfg = Config(**defaults).validate_fresh_training()
    if min(cfg.heads, cfg.key_dim, cfg.blocks, cfg.ff_dim) < 1 or cfg.seed < 0:
        raise ValueError('Invalid architecture dimensions or seed')
    return cfg, raw

def parser_defaults(cfg):
    from dataclasses import asdict
    values = {CLI_FIELDS.get(k,k):v for k,v in asdict(cfg).items()}
    values['days'] = cfg.historical_days or 0
    # Preserve automatic snapshot selection for the canonical dataset.
    values['data'] = None if cfg.data_path == Config().data_path else cfg.data_path
    return values
