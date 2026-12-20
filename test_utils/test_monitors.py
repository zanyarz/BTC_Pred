import unittest
import shlex
import subprocess
import sys
from config import Config, parser_defaults
from main_command_builder import DEFAULTS, build_command

class MonitorTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(Config().checkpoint_monitor, 'val_mae')
        self.assertEqual(Config().early_stopping_monitor, 'val_mae')
        for key in ('checkpoint_monitor', 'early_stopping_monitor', 'lr_monitor'):
            self.assertEqual(getattr(Config(), key), 'val_mae')
            self.assertEqual(getattr(Config(**{key: 'val_price_mae'}), key), 'val_price_mae')
            with self.assertRaises(ValueError):
                Config(**{key: 'invalid'})
            self.assertEqual(parser_defaults(Config(**{key: 'val_loss'}))[key], 'val_loss')

    def test_builder(self):
        for action in ('Train one model', 'Resume training', 'Experiment suite'):
            args = shlex.split(build_command(action, dict(DEFAULTS, checkpoint_monitor='val_loss', lr_monitor='val_price_mae')))
            self.assertEqual(args[args.index('--lr-monitor')+1], 'val_price_mae')
            self.assertEqual(args[args.index('--checkpoint-monitor')+1], 'val_loss')
            self.assertEqual(args[args.index('--early-stopping-monitor')+1], 'val_mae')

    def test_cli(self):
        result = subprocess.run([sys.executable, 'main.py', '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ('--checkpoint-monitor', '--early-stopping-monitor', '--lr-monitor'):
            self.assertIn(flag, result.stdout)
            result2 = subprocess.run([sys.executable, 'main.py', flag, 'invalid'], capture_output=True, text=True)
            self.assertEqual(result2.returncode, 2)
