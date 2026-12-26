"""Bahdanau attention encoder-decoder LSTM Q-network."""

def build_model(width, cfg):
    from tensorflow import keras
    L = keras.layers

    units = cfg['hidden_dims'][0]

    inputs = keras.Input((cfg['lookback'], width))

    # LSTM Encoder
    encoder_seq, h, c = L.LSTM(
        units,
        return_sequences=True,
        return_state=True
    )(inputs)

    # Bahdanau Attention
    query = L.Reshape((1, units))(h)

    query_proj = L.Dense(units, use_bias=False)(query)
    key_proj = L.Dense(units)(encoder_seq)

    scores = L.Dense(1, use_bias=False)(
        L.Activation("tanh")(query_proj + key_proj)
    )

    weights = L.Softmax(axis=1)(scores)

    context = keras.ops.sum(
        weights * encoder_seq,
        axis=1,
        keepdims=True
    )

    # LSTM Decoder
    x = L.LSTM(units)(
        context,
        initial_state=[h, c]
    )

    # Dense layers
    for units in cfg['hidden_dims'][1:]:
        x = L.Dense(
            units,
            activation=cfg['activation']
        )(x)

    # Linear Q-values
    outputs = L.Dense(3)(x)

    return keras.Model(inputs, outputs)