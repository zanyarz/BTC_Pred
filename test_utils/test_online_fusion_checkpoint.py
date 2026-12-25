import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

class OnlineFusionCheckpointTests(unittest.TestCase):
    def test_fresh_optimizer_roundtrip(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest('TensorFlow unavailable')
        from framework.online_learning import initialize_online_fusion
        with tempfile.TemporaryDirectory() as d:
            run = SimpleNamespace(path=Path(d), save=Mock(), logger=Mock())
            experts = [SimpleNamespace(cfg=SimpleNamespace(horizon=5)) for _ in range(2)]
            initialize_online_fusion(experts, 5, run, 'mse')
            model = tf.keras.models.load_model(run.path / 'fusion.keras')
            self.assertTrue(model.optimizer.built)
            self.assertGreater(len(model.optimizer.variables), 2)
            self.assertEqual(int(model.optimizer.iterations.numpy()), 0)
            model.train_on_batch(tf.ones((2, 2)), tf.zeros((2, 1)))
            model.save(run.path / 'trained.keras')
            restored = tf.keras.models.load_model(run.path / 'trained.keras')
            self.assertEqual(int(restored.optimizer.iterations.numpy()), 1)
            for a, b in zip(model.optimizer.variables, restored.optimizer.variables):
                tf.debugging.assert_near(tf.cast(a, tf.float32), tf.cast(b, tf.float32))
