"""Temporal LSTM Q-network."""
def build_model(width, cfg):
    from tensorflow import keras
    x = inputs = keras.Input((cfg['lookback'], width))
    x = keras.layers.LSTM(cfg['hidden_dims'][0])(x)
    for units in cfg['hidden_dims'][1:]:
        x = keras.layers.Dense(units, activation=cfg['activation'])(x)
    return keras.Model(inputs, keras.layers.Dense(3)(x))
