import unittest
import tempfile
import json
from pathlib import Path
from dataclasses import replace, asdict
from config import Config
from framework.registry import discover


class ArchitectureTests(unittest.TestCase):
    def test_named_models(self):
        cfg = Config(model='attention', blocks=2, ff_dim=16)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, settings in [('matching', cfg), ('other', replace(cfg, model='attention_unified')), ('depth', replace(cfg, blocks=3)), ('width', replace(cfg, ff_dim=32)), ('residual_activation', replace(cfg, activation_res='sigmoid'))]:
                p = root / name
                p.mkdir()
                (p / 'model.keras').touch()
                c = asdict(settings)
                c.pop('data_path')
                for file, value in [('config', c), ('status', {'status': 'completed'}), ('preprocessing', {'features': ['x'], 'center': [0], 'scale': [1], 'target': cfg.target, 'normalization': cfg.normalization, 'horizon': cfg.horizon}), ('target_scaling', {'scale': 2, 'center': 100, 'target': cfg.target})]:
                    (p / (file + '.json')).write_text(json.dumps(value))
            self.assertEqual({p.name for p in discover(root, cfg)}, {'matching'})
            self.assertEqual({p.name for p in discover(root, replace(cfg, model='attention_unified'))}, {'other'})
            self.assertEqual({p.name for p in discover(root, replace(cfg, blocks=3))}, {'depth'})
            self.assertEqual({p.name for p in discover(root, replace(cfg, ff_dim=32))}, {'width'})

        self.assertEqual(Config().activation_res, 'relu')

    def test_keras_dispatch(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest('TensorFlow unavailable')
        from framework.model import create_model, get_builder, SelfAttention
        from architectures.attention_unified import UnifiedSelfAttention, UnifiedCrossAttention
        from importlib import import_module
        with self.assertRaises(ValueError):
            get_builder('unknown')
        for name, cls in [('attention', SelfAttention), ('attention_unified', UnifiedSelfAttention), ('attention_residual_unified', UnifiedCrossAttention)]:
            for blocks, width in [(1, 8), (2, 16)]:
                with self.subTest(model=name, blocks=blocks, width=width):
                    cfg = Config(model=name, blocks=blocks, ff_dim=width, heads=2, key_dim=4)
                    self.assertIs(get_builder(name), import_module('architectures.' + name).build_model)
                    model = create_model(21, cfg)
                    self.assertEqual(sum(isinstance(l, cls) for l in model.layers), blocks)
                    self.assertEqual([l.units for l in model.layers if isinstance(l, tf.keras.layers.Dense)], [width] * (blocks + 1) + [1])
                    if name == 'attention_residual_unified':
                        self.assertEqual(sum(isinstance(l, tf.keras.layers.Activation) and l.activation == tf.keras.activations.relu for l in model.layers), blocks)
                    x = tf.reshape(tf.range(42, dtype=tf.float32), (2, 21)) / 42
                    y = model(x)
                    self.assertEqual(tuple(y.shape), (2, 1))
                    tf.debugging.assert_all_finite(y, 'Invalid output')
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / 'model.keras'
                        model.save(path)
                        loaded = tf.keras.models.load_model(path, compile=False)
                        tf.debugging.assert_near(y, loaded(x))

    def test_cross_attention_shapes(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest('TensorFlow unavailable')
        from architectures.attention_unified import UnifiedCrossAttention
        layer = UnifiedCrossAttention(num_heads=2, key_dim=4)
        y = layer([tf.ones((2, 3, 8)), tf.ones((2, 5, 8))])
        self.assertEqual(tuple(y.shape), (2, 3, 8))
        tf.debugging.assert_all_finite(y, 'Invalid cross-attention output')

    def test_residual_sigmoid(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest('TensorFlow unavailable')
        from framework.model import create_model
        cfg = Config(model='attention_residual_unified', activation_res='sigmoid', blocks=2, ff_dim=8, heads=2, key_dim=4)
        model = create_model(21, cfg)
        self.assertEqual(sum(isinstance(l, tf.keras.layers.Activation) and l.activation == tf.keras.activations.sigmoid for l in model.layers), 2)
        tf.debugging.assert_all_finite(model(tf.ones((2,21))), 'Invalid output')
