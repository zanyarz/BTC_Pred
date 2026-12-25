import unittest
import shlex
from dataclasses import replace
from config import load_config, parser_defaults, Config
from main_command_builder import build_command, DEFAULTS

class RunProfileTests(unittest.TestCase):
    def test_controlled_depth(self):
        from pathlib import Path
        names = sorted(p.stem for p in (Path(__file__).resolve().parents[1]/'configs').glob('run*.yaml'))
        self.assertEqual(names, ['run08'])
        cfg = load_config('run08')[0]
        self.assertEqual((cfg.model,cfg.blocks,cfg.epochs), ('attention_residual_unified_v1_2',4,100))
        for name in ('main_offline','main_live_online','main_live_ensemble'):
            profile = load_config(name)[0]
            self.assertEqual((profile.model,profile.blocks,profile.epochs),(cfg.model,4,100))
    def test_invalid_residual_activation(self):
        with self.assertRaises(ValueError): Config(activation_res='invalid')
    def test_ensemble_command(self):
        args = shlex.split(build_command('Live ensemble',dict(DEFAULTS,ensemble_horizon='5',ensemble_method='mean')))
        self.assertIn('--live-ensemble',args)
        self.assertNotIn('--model',args)
        self.assertNotIn('--activation-res',args)
