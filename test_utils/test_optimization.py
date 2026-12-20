import unittest
from config import Config

class OptimizationTests(unittest.TestCase):
    def test_defaults(self):
        c=Config()
        self.assertEqual((c.optimizer,c.lr_scheduler,c.clipnorm,c.warmup_epochs),('adam','none',0,0))
    def test_invalid(self):
        for kwargs in ({'weight_decay':.01},{'warmup_epochs':200},{'clipnorm':-1},{'lr_factor':1},{'lr_scheduler':'cosine','min_lr':.1}):
            with self.assertRaises(ValueError): Config(**kwargs)
    def test_schedule(self):
        try:
            from framework.optimization import epoch_lr
        except ModuleNotFoundError as e:
            if e.name=='tensorflow': self.skipTest('TensorFlow unavailable')
            raise
        c=Config(epochs=10,warmup_epochs=2,lr_scheduler='cosine')
        self.assertAlmostEqual(epoch_lr(c,0,0),.0005)
        self.assertAlmostEqual(epoch_lr(c,2,0),.001)
        self.assertAlmostEqual(epoch_lr(c,9,0),c.min_lr)
