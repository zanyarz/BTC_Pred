"""Temporal residual attention Q-network."""
def build_model(width, cfg):
    from tensorflow import keras
    from architectures.attention_unified import UnifiedSelfAttention, UnifiedCrossAttention

    L = keras.layers
    inputs = keras.Input((cfg['lookback'], width))
    x = inputs

    for _ in range(cfg['blocks']):
        x = L.Dense(cfg['hidden_dims'][0], activation=cfg['activation'])(x)
        residual = L.Activation(cfg['activation_res'])(x)
        x = UnifiedSelfAttention(num_heads=cfg['heads'], key_dim=cfg['key_dim'])(x)
        x = UnifiedCrossAttention(num_heads=cfg['heads'], key_dim=cfg['key_dim'])([x, residual])

    x = L.Flatten()(x)

    for units in cfg['hidden_dims'][1:]:
        x = L.Dense(units, activation=cfg['activation'])(x)
    return keras.Model(inputs, L.Dense(3)(x))
