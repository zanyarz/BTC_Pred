"""Shared GPU-first TensorFlow placement; lazy import for non-ML commands."""
from contextlib import contextmanager
from functools import wraps
from threading import Lock

_reported = set()
_lock = Lock()


def selected_device():
    import tensorflow as tf
    return '/GPU:0' if tf.config.list_logical_devices('GPU') else '/CPU:0'


@contextmanager
def device_scope(operation):
    import tensorflow as tf
    device = selected_device()
    with _lock:
        key = (operation, device)
        if key not in _reported:
            print(f'TensorFlow {operation} | selected device: {device}', flush=True)
            _reported.add(key)
    with tf.device(device):
        yield device


def device_call(operation, function, *args, **kwargs):
    with device_scope(operation):
        return function(*args, **kwargs)


def model_inputs(model, x):
    """Match a single-input model's declared container, including saved Functional models."""
    import tensorflow as tf
    try:
        structure = model.input
    except (AttributeError, ValueError):
        return x
    if structure is None or not tf.nest.is_nested(structure):
        return x
    if len(tf.nest.flatten(structure)) != 1:
        raise ValueError('Expected a single-input model')
    return tf.nest.pack_sequence_as(structure, [x])


def on_device(operation):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            return device_call(operation, function, *args, **kwargs)
        return wrapped
    return decorate
