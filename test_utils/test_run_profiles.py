import unittest
import shlex
from dataclasses import replace
from config import load_config, parser_defaults, Config
from main_command_builder import build_command, DEFAULTS

class RunProfileTests(unittest.TestCase):
    def test_controlled_depth(self):
        base = load_config('main')[0]
        for i in range(1,5):
            cfg = load_config(f'run{i:02}')[0]
            self.assertEqual(cfg, replace(base, blocks=i))
            self.assertEqual(cfg.model, 'attention_residual_unified')
            self.assertEqual(cfg.activation_res, 'relu')
            v = dict(DEFAULTS, config=f'run{i:02}')
            for k, value in parser_defaults(cfg).items():
                if k in v: v[k] = value if isinstance(value,bool) else str(value) if value is not None else ''
            args = shlex.split(build_command('Train one model',v))
            for flag, expected in [('--blocks',str(i)),('--activation-res','relu'),('--model',cfg.model)]:
                self.assertEqual(args[args.index(flag)+1],expected)
    def test_invalid_residual_activation(self):
        with self.assertRaises(ValueError): Config(activation_res='invalid')
    def test_ensemble_command(self):
        args = shlex.split(build_command('Live ensemble',dict(DEFAULTS,ensemble_horizon='5',ensemble_method='mean')))
        self.assertIn('--live-ensemble',args)
        self.assertNotIn('--model',args)
        self.assertNotIn('--activation-res',args)
