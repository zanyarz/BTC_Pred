"""Central loss selection; importing configuration does not require TensorFlow."""

LOSS_NAMES = ('mse', 'mae', 'combined_squared', 'combined_linear', 'huber',
              'log_cosh', 'power', 'quantile', 'cauchy', 'cvpsl')
FUSION_LOSS_NAMES = tuple(n for n in LOSS_NAMES if n != 'cvpsl')


def list_losses():
    return list(LOSS_NAMES)


def combined_squared(y_true, y_pred):
    """Square the sum of batch-level MSE and MAE for scalar regression."""
    import tensorflow as tf
    y_true = tf.reshape(tf.cast(y_true, y_pred.dtype), tf.shape(y_pred))
    error = y_true - y_pred
    mse = tf.reduce_mean(tf.square(error))
    mae = tf.reduce_mean(tf.abs(error))
    return tf.square(mse + mae)


def _error(y_true, y_pred):
    import tensorflow as tf
    return tf.reshape(tf.cast(y_true, y_pred.dtype), tf.shape(y_pred)) - y_pred


def combined_linear(y_true, y_pred):
    import tensorflow as tf
    e = _error(y_true, y_pred)
    return tf.reduce_mean(tf.square(e)) + tf.reduce_mean(tf.abs(e))


def power_loss(y_true, y_pred):
    import tensorflow as tf
    return tf.reduce_mean(tf.pow(tf.abs(_error(y_true, y_pred)), 1.5))


def quantile_loss(y_true, y_pred):
    import tensorflow as tf
    e = _error(y_true, y_pred)
    return tf.reduce_mean(tf.maximum(0.75 * e, -0.25 * e))


def cauchy_loss(y_true, y_pred):
    import tensorflow as tf
    e = _error(y_true, y_pred)
    c = tf.cast(0.1, e.dtype)
    return tf.reduce_mean(0.5 * tf.square(c) * tf.math.log1p(tf.square(e / c)))


def volume_loss(y_true, y_pred):
    import tensorflow as tf
    return tf.reduce_mean(tf.abs(y_true[..., 1] - y_pred[..., 1]))


def cvpsl(y_true, y_pred):
    import tensorflow as tf
    y_true = tf.cast(y_true, y_pred.dtype)
    tf.debugging.assert_equal(tf.shape(y_true), tf.shape(y_pred))
    tf.debugging.assert_equal(tf.shape(y_pred)[-1], 2)
    price = tf.reduce_mean(tf.abs(y_true[..., 0] - y_pred[..., 0]))
    return tf.square(2*price + 2*volume_loss(y_true, y_pred))
    #return price + volume_loss(y_true, y_pred)

def register_losses():
    from tensorflow import keras
    for loss in (combined_squared, combined_linear, power_loss, quantile_loss, cauchy_loss, cvpsl):
        keras.utils.register_keras_serializable(package='BTC_Pred')(loss)


def get_loss(name):
    match name:
        case 'cvpsl':
            register_losses()
            return cvpsl
        case 'mse':
            return 'mse'
        case 'mae':
            return 'mae'
        case 'combined_squared':
            register_losses()
            return combined_squared
        case 'combined_linear':
            register_losses()
            return combined_linear
        case 'huber':
            from tensorflow import keras
            return keras.losses.Huber(delta=0.1)
        case 'log_cosh':
            from tensorflow import keras
            return keras.losses.LogCosh()
        case 'power':
            register_losses()
            return power_loss
        case 'quantile':
            register_losses()
            return quantile_loss
        case 'cauchy':
            register_losses()
            return cauchy_loss
        case _:
            raise ValueError(f'Unknown loss: {name}. Available losses: {list_losses()}')


def choose_fusion_loss(interactive=None):
    """Prompt once for fresh learned fusion; noninteractive runs retain MSE."""
    import sys
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        return 'mse'
    print('The default ensemble fusion loss is MSE.')
    if input('Would you like to see a list of available loss functions? [y/N]: ').strip().lower() not in ('y', 'yes'):
        return 'mse'
    names = list(FUSION_LOSS_NAMES)
    for i, name in enumerate(names, 1):
        print(f'{i}. {name}')
    while True:
        choice = input('Select fusion loss [1]: ').strip() or '1'
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            return names[int(choice)-1]
        print('Invalid selection. Please select a listed number.')
