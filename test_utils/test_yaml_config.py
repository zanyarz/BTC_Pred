import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from config import Config, load_config, parser_defaults, list_configs
from main_command_builder import build_command, DEFAULTS
import argparse
import shlex


class YAMLConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        p = patch('config.CONFIG_DIR', self.root)
        p.start()
        self.addCleanup(p.stop)
        (self.root / 'defaults.yaml').write_text('{}\n')
        (self.root / 'full_ops.yaml').write_text('optimizer: adamw\nlr_scheduler: cosine\nwarmup_epochs: 5\nblocks: 3\nff_dim: 64\nfeature_set: extended_price\nnormalization: standard\ntarget: absolute\n')

    def test_defaults(self):
        self.assertEqual(load_config('defaults')[0], Config())

    def test_optimized(self):
        cfg, _ = load_config('full_ops')
        self.assertEqual((cfg.optimizer, cfg.lr_scheduler, cfg.warmup_epochs), ('adamw', 'cosine', 5))
        self.assertEqual((cfg.blocks, cfg.ff_dim), (3, 64))
        self.assertEqual((cfg.feature_set, cfg.normalization, cfg.target), ('extended_price', 'standard', 'absolute'))

    def test_override(self):
        cfg, _ = load_config('full_ops')
        p = argparse.ArgumentParser()
        for name in ('epochs', 'blocks', 'ff-dim'):
            p.add_argument('--' + name, type=int)
        p.add_argument('--shuffle', action=argparse.BooleanOptionalAction)
        p.set_defaults(**parser_defaults(cfg))
        args = p.parse_args(['--epochs', '300', '--no-shuffle', '--blocks', '4', '--ff-dim', '256'])
        self.assertEqual((args.epochs, args.shuffle, args.optimizer, args.blocks, args.ff_dim), (300, False, 'adamw', 4, 256))

    def test_invalid(self):
        p = self.root / 'bad.yaml'
        for text in ('epochs: true', 'unknown: 1', 'optimizer: invalid', 'epochs: [1]', '[broken', 'blocks: 0', 'ff_dim: -1', 'heads: 0', 'key_dim: 0', 'blocks: true', 'hidden_dim: 128'):
            with self.subTest(text=text):
                p.write_text(text)
                with self.assertRaises(ValueError):
                    load_config('bad')
        self.assertEqual(list_configs(), ['bad', 'defaults', 'full_ops'])
        with self.assertRaises(ValueError):
            load_config('../bad')

    def test_gui_command(self):
        v = dict(DEFAULTS, config='full_ops', blocks='3', ff_dim='64')
        args = shlex.split(build_command('Train one model', v))
        for flag, value in [('--config', 'full_ops'), ('--blocks', '3'), ('--ff-dim', '64')]:
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn('--hidden-dim', args)
        with self.assertRaises(ValueError):
            build_command('Train one model', dict(v, blocks='0'))
