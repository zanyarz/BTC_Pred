"""Baseline three-action Q-network; compilation belongs to Deep RL."""
def build_model(width, cfg):
    from tensorflow import keras
    return keras.Sequential([
        keras.layers.Input((width,)),
        *[keras.layers.Dense(n, activation=cfg['activation']) for n in cfg['hidden_dims']],
        keras.layers.Dense(3),
    ])
