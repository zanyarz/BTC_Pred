from tensorflow import keras
from tensorflow.keras import layers
from framework.model import SelfAttention


def build_model(n_features, cfg):
    n = getattr(cfg, 'lookback', 1)
    if n == 1:
        inputs = keras.Input(shape=(n_features,))
        x = layers.Reshape((n_features, 1))(inputs)
    else:
        inputs = keras.Input(shape=(n, n_features))
        x = inputs

    for _ in range(cfg.blocks):
        x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
        x = SelfAttention(num_heads=cfg.heads, key_dim=cfg.key_dim)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
    outputs = layers.Dense(1)(x)
    return keras.Model(inputs=inputs, outputs=outputs)
