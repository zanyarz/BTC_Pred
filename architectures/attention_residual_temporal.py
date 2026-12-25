"""Chronological Unified Attention using the v1.2 residual topology."""
from tensorflow import keras
from tensorflow.keras import layers
from architectures.attention_unified import UnifiedSelfAttention, UnifiedCrossAttention


def build_model(n_features, cfg):

    n = getattr(cfg, 'lookback', 1)
    if n == 1:
        inputs = keras.Input(shape=(n_features,))
        x1 = layers.Reshape((n_features, 1))(inputs)
        x = layers.Reshape((n_features, 1))(inputs)
    else:
        inputs = keras.Input(shape=(n, n_features))
        x1 = layers.Dense(cfg.ff_dim)(inputs)
        x = inputs

    for i in range(cfg.blocks):

        x = layers.Dense(
            cfg.ff_dim,
            activation=cfg.activation
        )(x + x1 if i > 0 else x)

        residual = layers.Activation(cfg.activation_res)(x + x1)

        x = UnifiedSelfAttention(
            num_heads=cfg.heads,
            key_dim=cfg.key_dim
        )(x)

        x = UnifiedCrossAttention(
            num_heads=cfg.heads,
            key_dim=cfg.key_dim
        )([x, residual])

    x = layers.Flatten()(x)
    x = layers.Dense(cfg.ff_dim, activation=cfg.activation)(x)
    outputs = layers.Dense(1)(x)

    return keras.Model(inputs=inputs, outputs=outputs)
