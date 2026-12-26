from tensorflow import keras
from tensorflow.keras import layers
from architectures.attention_unified import (
    UnifiedSelfAttention,
    UnifiedCrossAttention
)
from architectures.gata import GATA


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

    # Initial projection
    input_dense = layers.Dense(
        cfg.ff_dim,
        activation=cfg.activation
    )

    # Shared block parameters
    shared_dense = layers.Dense(
        cfg.ff_dim,
        activation=cfg.activation
    )

    shared_self = UnifiedSelfAttention(
        num_heads=cfg.heads,
        key_dim=cfg.key_dim
    )

    shared_cross = UnifiedCrossAttention(
        num_heads=cfg.heads,
        key_dim=cfg.key_dim
    )

    # Shared GATA mechanism
    shared_gata = GATA(
        temporal=(n > 1)
    )

    for i in range(cfg.blocks):

        if i == 0:
            x = input_dense(x)
        else:
            x = shared_dense(x + x1)

        residual = layers.Activation(
            cfg.activation_res
        )(x + x1)

        x, attention_scores = shared_self(
            x,
            return_attention_scores=True
        )

        x = shared_gata([x, attention_scores])

        x = shared_cross([x, residual])

    x = layers.Flatten()(x)
    x = layers.Dense(
        cfg.ff_dim,
        activation=cfg.activation
    )(x)

    outputs = layers.Dense(1)(x)

    return keras.Model(inputs=inputs, outputs=outputs)