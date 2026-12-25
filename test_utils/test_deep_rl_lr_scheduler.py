import unittest
from pathlib import Path
from framework.deep_rl_models import load_rl_config
from framework.deep_rl_agent import DeepAgent

class DeepLRTests(unittest.TestCase):
    def test_profiles(self):
        for p in Path('configs/deep_rl').glob('*.yaml'):
            c=load_rl_config(p.stem)
            self.assertEqual(c['lr_scheduler'], 'reinforcement')
            self.assertEqual(c['online_lr_scheduler'], 'reinforcement')
    def test_independent_modes_and_recovery(self):
        c=load_rl_config('dqn01', {'lr_scheduler':'constant'})
        a=DeepAgent.__new__(DeepAgent); a.cfg=c; a.online=False
        self.assertIsNone(a.make_lr_controller())
        a.online=True; a.lr_controller=a.make_lr_controller()
        a.lr_controller.step(1.,c['learning_rate'])
        saved=a.lr_state(); a.restore_lr(saved)
        self.assertEqual(a.lr_state(),saved)
        b=a.make_lr_controller(); self.assertIsNone(b.pending)
    def test_legacy(self):
        a=DeepAgent.__new__(DeepAgent); a.cfg={}; a.online=True
        self.assertIsNone(a.make_lr_controller())
