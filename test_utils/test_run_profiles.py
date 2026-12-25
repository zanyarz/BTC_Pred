import unittest
import shlex
from dataclasses import replace
from config import load_config, parser_defaults, Config
from main_command_builder import build_command, DEFAULTS

class RunProfileTests(unittest.TestCase):
    def test_controlled_depth(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import yaml
        _, raw = load_config('main')
        base = yaml.safe_load(raw)
        with TemporaryDirectory() as tmp, patch('config.CONFIG_DIR', Path(tmp)):
            for depth in (1, 2, 4):
                name = f'test_depth_{depth}'
                values = dict(base, model='attention_residual_unified_v1_2', blocks=depth, epochs=100)
                (Path(tmp)/f'{name}.yaml').write_text(yaml.safe_dump(values))
                profile = load_config(name)[0]
                self.assertEqual((profile.model,profile.blocks,profile.epochs),
                                 ('attention_residual_unified_v1_2',depth,100))
    def test_invalid_residual_activation(self):
        with self.assertRaises(ValueError): Config(activation_res='invalid')
    def test_ensemble_command(self):
        args = shlex.split(build_command('Live ensemble',dict(DEFAULTS,ensemble_horizon='5',ensemble_method='mean')))
        self.assertIn('--live-ensemble',args)
        self.assertNotIn('--model',args)
        self.assertNotIn('--activation-res',args)
