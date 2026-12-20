import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from framework.offline_fusion import build_predict_fn, predict_batches


class FusionPredictionTests(unittest.TestCase):
    def test_batch_order_and_single_function(self):
        x = np.arange(21, dtype=np.float32).reshape(7, 3)
        sizes = []
        def predict(batch):
            sizes.append(len(batch))
            return batch.sum(axis=1, keepdims=True)
        with patch('framework.offline_fusion.build_predict_fn', return_value=predict) as build:
            result = predict_batches(None, x, batch_size=3)
        build.assert_called_once_with(None, (3,))
        self.assertEqual(sizes, [3, 3, 1])
        np.testing.assert_array_equal(result, x.sum(axis=1, keepdims=True))

    def test_invalid_inputs(self):
        for x, size in [(np.empty((0, 3)), 256), (np.ones((2, 3)), 0)]:
            with self.assertRaises(ValueError):
                predict_batches(None, x, size)

    @unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow unavailable')
    def test_tensorflow_equivalence_and_trace_count(self):
        import tensorflow as tf
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(3,)), tf.keras.layers.Dense(8, activation='elu'),
            tf.keras.layers.Dropout(.5), tf.keras.layers.Dense(1)])
        x = np.random.default_rng(42).normal(size=(517, 3)).astype(np.float32)
        expected = model.predict(x, batch_size=256, verbose=0)
        np.testing.assert_allclose(predict_batches(model, x), expected, rtol=1e-5, atol=1e-6)
        fn = build_predict_fn(model, (3,))
        fn(x[:256])
        count = fn.experimental_get_tracing_count()
        fn(x[:5]); fn(x[:1]); fn(x[:128])
        self.assertEqual(fn.experimental_get_tracing_count(), count)
