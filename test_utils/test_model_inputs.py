import importlib.util
import tempfile
import unittest
import warnings
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow unavailable')
class ModelInputTests(unittest.TestCase):
    def test_saved_models_and_incremental_training(self):
        import tensorflow as tf
        import numpy as np
        from framework.device import model_inputs
        from framework.offline_fusion import predict_batches
        from framework.online_learning import make_incremental_step
        x = np.ones((4, 3), dtype=np.float32)
        y = np.zeros((4, 1), dtype=np.float32)
        for kind in ('tensor', 'list', 'dict', 'sequential'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                i = tf.keras.Input((3,), name='features')
                if kind == 'sequential':
                    m = tf.keras.Sequential([i, tf.keras.layers.Dense(1)])
                else:
                    inputs = {'features': i} if kind == 'dict' else [i] if kind == 'list' else i
                    m = tf.keras.Model(inputs, tf.keras.layers.Dense(1)(i))
                m.compile(optimizer='adam', loss='mse')
                path = Path(tmp) / 'model.keras'
                m.save(path)
                m = tf.keras.models.load_model(path, compile=False)
                m.compile(optimizer='adam', loss='mse')
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', message=r'The structure of `inputs`.*', category=UserWarning)
                    expected = np.asarray(m(model_inputs(m, x), training=False))
                    np.testing.assert_allclose(predict_batches(m, x, 2), expected, atol=1e-6)
                    step = make_incremental_step(m, tf)
                    step(x, y)
                    self.assertEqual(int(m.optimizer.iterations.numpy()), 1)
