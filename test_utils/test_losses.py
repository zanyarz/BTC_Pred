import importlib.util
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from config import Config, load_config, parser_defaults
from framework.losses import get_loss, list_losses
from main_command_builder import DEFAULTS, build_command


class LossConfigTests(unittest.TestCase):
    def test_defaults_and_choices(self):
        self.assertEqual(Config().loss, 'mse')
        self.assertEqual(list_losses(), ['mse', 'mae', 'combined_squared', 'combined_linear', 'huber', 'log_cosh', 'power', 'quantile', 'cauchy', 'cvpsl'])
        self.assertEqual(get_loss('mse'), 'mse')
        self.assertEqual(get_loss('mae'), 'mae')
        with self.assertRaises(ValueError): Config(loss='unknown')
        with self.assertRaises(ValueError): get_loss('unknown')

    def test_yaml_and_builder(self):
        with tempfile.TemporaryDirectory() as tmp, patch('config.CONFIG_DIR', Path(tmp)):
            (Path(tmp)/'old.yaml').write_text('{}\n')
            (Path(tmp)/'new.yaml').write_text('loss: combined_squared\n')
            self.assertEqual(load_config('old')[0].loss, 'mse')
            self.assertEqual(parser_defaults(load_config('new')[0])['loss'], 'combined_squared')
        args = shlex.split(build_command('Train one model', dict(DEFAULTS, loss='combined_squared')))
        self.assertEqual(args[args.index('--loss')+1], 'combined_squared')
        args = shlex.split(build_command('Resume training', dict(DEFAULTS, model_id='old', loss='combined_squared')))
        self.assertNotIn('--loss', args)

    def test_all_catalog_choices(self):
        for name in list_losses():
            with self.subTest(loss=name):
                self.assertEqual(Config(loss=name).loss, name)
                args = shlex.split(build_command('Train one model', dict(DEFAULTS, loss=name)))
                self.assertEqual(args[args.index('--loss')+1], name)


@unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow unavailable')
class LossRuntimeTests(unittest.TestCase):
    def test_formula_and_shape(self):
        import tensorflow as tf
        loss = get_loss('combined_squared')
        # errors 1 and 3: MSE=5, MAE=2, squared sum=49
        self.assertAlmostEqual(float(loss(tf.constant([1., 3.]), tf.zeros((2,1)))), 49.)

    def test_serialization_and_training(self):
        import numpy as np
        from tensorflow import keras
        from framework.losses import register_losses
        register_losses()
        model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
        model.compile(optimizer='adam', loss=get_loss('combined_squared'), metrics=['mae'])
        x = np.array([[1.], [2.]], dtype='float32'); y = np.array([1., 2.], dtype='float32')
        model.train_on_batch(x,y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.keras'; model.save(path)
            restored = keras.models.load_model(path)
            self.assertIs(restored.loss, get_loss('combined_squared'))
            self.assertEqual(int(restored.optimizer.iterations.numpy()), 1)
            restored.train_on_batch(x,y)
            self.assertEqual(int(restored.optimizer.iterations.numpy()), 2)

    def test_new_loss_formulas_and_gradients(self):
        import math
        import tensorflow as tf
        # Signed residuals +0.05 and -0.2; exercise both Huber branches.
        errors = [0.05, -0.2]
        expected = {
            'combined_linear': sum(e*e+abs(e) for e in errors)/2,
            'huber': (0.5*0.05**2+0.1*(0.2-0.05))/2,
            'log_cosh': sum(math.log(math.cosh(e)) for e in errors)/2,
            'power': sum(abs(e)**1.5 for e in errors)/2,
            'quantile': (0.75*0.05+0.25*0.2)/2,
            'cauchy': sum(0.005*math.log1p((e/0.1)**2) for e in errors)/2,
        }
        for name, value in expected.items():
            with self.subTest(loss=name):
                loss = get_loss(name)
                pred = tf.Variable([[0.], [0.]])
                with tf.GradientTape() as tape:
                    result = loss(tf.constant(errors), pred)
                self.assertAlmostEqual(float(result), value, places=6)
                grad = tape.gradient(result, pred)
                self.assertEqual(tuple(grad.shape), (2, 1))
                self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(grad))))
                self.assertLess(float(grad[0,0]), 0.)
                self.assertGreater(float(grad[1,0]), 0.)

    def test_new_loss_serialization_and_training(self):
        import numpy as np
        from tensorflow import keras
        x = np.array([[1.], [2.]], dtype='float32')
        y = np.array([1., 2.], dtype='float32')
        for name in list_losses()[3:-1]:
            with self.subTest(loss=name), tempfile.TemporaryDirectory() as tmp:
                model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
                model.compile(optimizer='adam', loss=get_loss(name), metrics=['mae'])
                model.train_on_batch(x,y)
                path = Path(tmp)/'model.keras'
                model.save(path)
                restored = keras.models.load_model(path)
                self.assertEqual(keras.losses.serialize(restored.loss), keras.losses.serialize(get_loss(name)))
                self.assertEqual(int(restored.optimizer.iterations.numpy()), 1)
                restored.train_on_batch(x,y)
                self.assertEqual(int(restored.optimizer.iterations.numpy()), 2)


class LossConsistencyTests(unittest.TestCase):
    def test_online_objectives(self):
        from types import SimpleNamespace as NS
        from framework.online_learning import objective_metadata
        experts=[NS(id='old',cfg=NS()),NS(id='new',cfg=NS(loss='combined_squared'))]
        for method,scope in [('mean','experts'),('learned','both'),('learned','fusion')]:
            meta=objective_metadata(experts,method,scope)
            self.assertEqual([e['loss'] for e in meta['experts']],['mse','combined_squared'])
            self.assertEqual(meta['experts'][0]['adaptive'],scope!='fusion')
            self.assertEqual(meta['fusion'],None if method=='mean' else dict(loss='mse',adaptive=True))

    def test_command_center_loss_entries(self):
        import csv
        root=Path(__file__).resolve().parents[1]
        with (root/'command_center.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len({r['number'] for r in rows}),len(rows))
        commands=[shlex.split(r['command']) for r in rows]
        for loss in list_losses():
            self.assertTrue(any('--loss' in a and a[a.index('--loss')+1]==loss for a in commands))
        for action in ('Online individual','Online ensemble','Recover online session'):
            args=shlex.split(build_command(action,dict(DEFAULTS,loss='combined_squared',online_resume='saved' if action=='Recover online session' else '')))
            self.assertNotIn('--loss',args)
