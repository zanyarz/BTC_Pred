import unittest
from config import Config

class OptimizationTests(unittest.TestCase):
    def test_defaults(self):
        c=Config()
        self.assertEqual((c.optimizer,c.lr_scheduler,c.clipnorm,c.warmup_epochs),('adam','none',0,0))
    def test_invalid(self):
        for kwargs in ({'weight_decay':.01},{'warmup_epochs':-1},{'clipnorm':-1},{'lr_factor':1},{'lr_scheduler':'cosine','min_lr':.1}):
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

    def test_cosine_continuation_clamps_at_original_endpoint(self):
        try:
            from framework.optimization import epoch_lr
        except ModuleNotFoundError as e:
            if e.name == 'tensorflow': self.skipTest('TensorFlow unavailable')
            raise
        c=Config(epochs=100,warmup_epochs=5,lr_scheduler='cosine')
        self.assertAlmostEqual(epoch_lr(c,199,0,200),c.min_lr)
        self.assertAlmostEqual(epoch_lr(c,200,c.min_lr,200),c.min_lr)
        self.assertAlmostEqual(epoch_lr(c,299,c.min_lr,200),c.min_lr)
        self.assertGreater(epoch_lr(c,100,c.min_lr,200),c.min_lr)

    def test_resume_builder_additional_epochs(self):
        from main_command_builder import DEFAULTS, build_command
        import shlex
        args=shlex.split(build_command('Resume training',dict(DEFAULTS,model_id='example',epochs='100')))
        self.assertEqual(args[args.index('--epochs')+1],'100')
        self.assertNotIn('--warmup-epochs',args)

    def test_short_resume_preserves_warmup(self):
        from dataclasses import replace, asdict
        original = Config(epochs=10, warmup_epochs=5, lr_scheduler='cosine')
        for extra in (1, 3, 5):
            resumed = replace(original, epochs=extra)
            self.assertEqual(resumed.warmup_epochs, 5)
            self.assertEqual(Config(**asdict(resumed)), resumed)
            with self.assertRaisesRegex(ValueError, 'Fresh training'):
                resumed.validate_fresh_training()
        self.assertIs(original.validate_fresh_training(), original)

    def test_short_resume_builder(self):
        from main_command_builder import DEFAULTS, build_command
        import shlex
        args = shlex.split(build_command('Resume training', dict(DEFAULTS, model_id='example', epochs='3', warmup_epochs='5')))
        self.assertEqual(args[args.index('--epochs')+1], '3')
        self.assertNotIn('--warmup-epochs', args)
