import unittest, importlib.util
import numpy as np
from framework.dataset import price_output, scale_targets
from config import Config

class CVPSLTests(unittest.TestCase):
    def test_legacy_and_dual_scaling(self):
        s=dict(center=100,scale=10)
        np.testing.assert_allclose(scale_targets([110,90],s),[1,-1])
        s.update(volume_center=5,volume_scale=2)
        np.testing.assert_allclose(scale_targets([[110,7],[90,3]],s),[[1,1],[-1,-1]])
        np.testing.assert_allclose(price_output([[1,7],[2,8]]),[1,2])
    def test_config(self):
        self.assertEqual(Config(loss='cvpsl').loss,'cvpsl')
        with self.assertRaises(ValueError): Config(fusion_loss='cvpsl')
    @unittest.skipUnless(importlib.util.find_spec('tensorflow'),'TensorFlow unavailable')
    def test_training_and_reload(self):
        import tempfile
        from pathlib import Path
        from tensorflow import keras
        from framework.losses import get_loss
        loss=get_loss('cvpsl')
        self.assertAlmostEqual(float(loss(np.array([[1.,3.],[3.,5.]],dtype='float32'),np.zeros((2,2),dtype='float32'))),36.)
        m=keras.Sequential([keras.Input((1,)),keras.layers.Dense(2)])
        m.compile(optimizer='adam',loss=loss)
        x=np.ones((2,1),dtype='float32'); y=np.ones((2,2),dtype='float32')
        m.train_on_batch(x,y)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.keras'; m.save(path)
            restored=keras.models.load_model(path)
            self.assertEqual(restored.output_shape[-1],2)
            restored.train_on_batch(x,y)
