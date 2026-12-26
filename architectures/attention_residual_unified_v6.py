from tensorflow import keras
from tensorflow.keras import layers
from architectures.attention_unified import (
    UnifiedSelfAttention,
    UnifiedCrossAttention
)


def build_model(n_features, cfg):

    n = getattr(cfg, 'lookback', 1)

    if n == 1:
        inputs = keras.Input(shape=(n_features,))
        x1 = layers.Reshape((n_features, 1))(inputs)
        res = layers.Reshape((n_features, 1))(inputs)
        x = layers.Reshape((n_features, 1))(inputs)
    else:
        inputs = keras.Input(shape=(n, n_features))
        x1 = layers.Dense(cfg.ff_dim)(inputs)
        res = layers.Dense(cfg.ff_dim)(inputs)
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

    #shared_self = UnifiedSelfAttention(
    #    num_heads=cfg.heads,
    #    key_dim=cfg.key_dim
    #)

    shared_cross = UnifiedCrossAttention(
        num_heads=cfg.heads,
        key_dim=cfg.key_dim
    )

    for i in range(cfg.blocks):

        if i == 0:
            x = input_dense(x)
            x1 = input_dense(x1)
            res = input_dense(res)
        else:
            x = shared_dense(x + x1 + res)
            x1 = shared_dense(x + x1 + res)
            res = shared_dense(x + x1 +res)

        merge = layers.Activation(
            cfg.activation_res
        )(x + x1 + res)

        x = shared_cross([x, merge])

    x = layers.Flatten()(x)
    x = layers.Dense(
        cfg.ff_dim,
        activation=cfg.activation
    )(x)

    outputs = layers.Dense(1)(x)

    return keras.Model(inputs=inputs, outputs=outputs)