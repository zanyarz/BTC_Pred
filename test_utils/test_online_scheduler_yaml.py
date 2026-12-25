import argparse
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from config import load_config, parser_defaults, list_configs
from framework.online_scheduler import DEFAULTS, CHOICES
from main_command_builder import DEFAULTS as GUI, build_command

class OnlineSchedulerYAMLTests(unittest.TestCase):
    def test_profiles(self):
        for name in list_configs():
            cfg, raw = load_config(name)
            for k,v in DEFAULTS.items():
                self.assertEqual(getattr(cfg,k), "reinforcement" if k=="online_lr_scheduler" and name in ("main_live_ensemble", "main_live_online", "main_live_ensemble_online", "main_live_online_adaptive", "main_live_ensemble_adaptive", "main_offline") else v)
                self.assertIn(k+':',raw)
    def test_profile_and_override(self):
        with tempfile.TemporaryDirectory() as d, patch('config.CONFIG_DIR',Path(d)):
            p=Path(d)/'custom.yaml'
            p.write_text('online_lr_scheduler: adaptive\nonline_lr_cycle: 20\n')
            cfg,_=load_config('custom')
            parser=argparse.ArgumentParser()
            for k,v in DEFAULTS.items():
                parser.add_argument('--'+k.replace('_','-'),type=type(v))
            parser.set_defaults(**parser_defaults(cfg))
            self.assertEqual(parser.parse_args([]).online_lr_scheduler,'adaptive')
            self.assertEqual(parser.parse_args(['--online-lr-scheduler','constant']).online_lr_scheduler,'constant')
            self.assertEqual(parser.parse_args([]).online_lr_cycle,20)
            p.write_text('online_lr_cycle: 0\n')
            with self.assertRaises(ValueError): load_config('custom')
    def test_builder_explicit_default(self):
        cmd=shlex.split(build_command('Online individual',dict(GUI,online_lr_scheduler='constant')))
        self.assertEqual(cmd[cmd.index('--online-lr-scheduler')+1],'constant')
        cmd=shlex.split(build_command('Recover online session',dict(GUI,online_resume='abc')))
        self.assertNotIn('--online-lr-scheduler',cmd)
