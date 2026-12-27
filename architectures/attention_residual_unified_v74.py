from tensorflow import keras
from tensorflow.keras import layers
from architectures.attention_unified import (
    UnifiedCrossAttention
)


def build_model(n_features, cfg):

    n = getattr(cfg, 'lookback', 1)

    if n == 1:
        inputs = keras.Input(shape=(n_features,))
        x = x1 = layers.Reshape((n_features, 1))(inputs)
    else:
        inputs = keras.Input(shape=(n, n_features))
        x1 = layers.Dense(cfg.ff_dim)(inputs)
        x = inputs

    # Initial projection
    input_dense = layers.Dense(
        cfg.ff_dim,
        activation=cfg.activation
    )

    shared_cross = UnifiedCrossAttention(
        num_heads=cfg.heads,
        key_dim=cfg.key_dim
    )

    # Independent normalization layers, shared across blocks
    norm1 = layers.LayerNormalization()
    norm3 = layers.LayerNormalization()

    for i in range(cfg.blocks):

        if i == 0:
            x = input_dense(x)
            x1 = input_dense(x1)
        else:
            # Parameter-free stream evolution
            x = layers.Activation(
                cfg.activation
            )(x + x1)

            x1 = layers.Activation(
                cfg.activation
            )(x + x1)


        x = norm1(x + shared_cross([x, x]))

        merge = layers.Activation(cfg.activation_res)(
                    layers.Activation('sigmoid')(x + x1) * (
                    layers.Activation('sigmoid')(x1) *
                    layers.Activation('tanh')(x)
                    )
                )

        x = norm3(x + shared_cross([x, merge]))

    x = layers.Flatten()(x)

    outputs = layers.Dense(1)(x)

    return keras.Model(inputs=inputs, outputs=outputs)
