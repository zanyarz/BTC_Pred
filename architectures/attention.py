from tensorflow import keras
from tensorflow.keras import layers
from framework.model import SelfAttention


def build_model(n_features, cfg):
    inputs = keras.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inputs)

    for _ in range(cfg.blocks):
        x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
        x = SelfAttention(num_heads=cfg.heads, key_dim=cfg.key_dim)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
    outputs = layers.Dense(1)(x)
    return keras.Model(inputs=inputs, outputs=outputs)
