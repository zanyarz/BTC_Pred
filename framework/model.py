from framework.device import device_call, device_scope, on_device
import importlib
from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers
from framework.losses import get_loss, register_losses

register_losses()

@keras.utils.register_keras_serializable()
class SelfAttention(layers.Layer):
    def __init__(self, num_heads=12, key_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)

    def build(self, input_shape):
        self.attention.build(input_shape, input_shape)
        super().build(input_shape)

    def call(self, x):
        return self.attention(x, x)

    def get_config(self):
        return {**super().get_config(), "num_heads": self.num_heads, "key_dim": self.key_dim}


def list_models():
    folder = Path(__file__).resolve().parent.parent / 'architectures'
    return sorted(p.stem for p in folder.glob('*.py')
                  if p.is_file() and p.stem.isidentifier()
                  and not p.name.startswith('_'))


def get_builder(model_name):
    available = list_models()
    if model_name not in available:
        raise ValueError(f'Unknown model: {model_name}. Available models: {available}')
    module = importlib.import_module(f'architectures.{model_name}')
    builder = getattr(module, 'build_model', None)
    if not callable(builder):
        raise ValueError(f'{model_name} must define build_model(n_features, cfg)')
    return builder


@on_device('model construction')
def create_model(n_features, cfg):
    model = get_builder(cfg.model)(n_features, cfg)
    model.compile(optimizer=make_optimizer(cfg), loss=get_loss(cfg.loss), metrics=['mae'])
    return model


def make_optimizer(cfg):
    kwargs = dict(learning_rate=cfg.learning_rate)
    if cfg.clipnorm:
        kwargs['global_clipnorm'] = cfg.clipnorm
    if cfg.optimizer == 'adamw':
        return keras.optimizers.AdamW(weight_decay=cfg.weight_decay, **kwargs)
    return keras.optimizers.Adam(**kwargs)
