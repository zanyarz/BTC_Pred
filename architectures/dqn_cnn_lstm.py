"""CNN-LSTM temporal Q-network."""

def build_model(width, cfg):
    from tensorflow import keras
    L = keras.layers

    units = cfg['hidden_dims'][0]

    x = inputs = keras.Input((cfg['lookback'], width))

    x = L.Conv1D(
        filters=units,
        kernel_size=cfg['kernel_size'],
        padding='causal',
        activation=cfg['activation']
    )(x)

    x = L.LSTM(units)(x)

    for units in cfg['hidden_dims'][1:]:
        x = L.Dense(units, activation=cfg['activation'])(x)

    return keras.Model(inputs, L.Dense(3)(x))