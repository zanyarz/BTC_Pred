import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from framework.recovery_selection import select_recovery, session_kind
from main_command_builder import DEFAULTS, build_command

class RecoverySelectionTests(unittest.TestCase):
    def test_filter_and_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name, rl in [('plain',False),('adaptive',True)]:
                p=root/'live'/name; p.mkdir(parents=True)
                (p/'live_config.json').write_text('{}')
                (p/'live_state.json').write_text(json.dumps(dict(live_mode='rolling_partial_dollar_bias_v1',identity={'model_id':'x'},rl_settings={'seed':42} if rl else None)))
            p=root/'trading/classical/trade'; p.mkdir(parents=True)
            (p/'trading_recovery.json').write_text('{"kind":"online_classical"}')
            self.assertIsNone(session_kind(p))
            (p/'trading_latest.json').write_text('{"generation":"a"}')
            q=p/'trading_snapshots/a'; q.mkdir(parents=True); (q/'state.json').write_text('{}')
            with patch('sys.stdin.isatty',return_value=True), patch('builtins.input',side_effect=['99','2']):
                self.assertEqual(select_recovery(root,'rl','--live-rl-recover'),'trade')
            with patch('sys.stdin.isatty',return_value=True), patch('builtins.input',return_value=''):
                self.assertEqual(select_recovery(root,'live','--live-recover'),'plain')
            with patch('sys.stdin.isatty',return_value=False):
                with self.assertRaises(ValueError): select_recovery(root,'rl','--live-rl-recover')
    def test_builder(self):
        for action,flag,key in [('Recover live session','--live-recover','live_resume'),('Recover online session','--live-online-recover','online_resume'),('Recover RL','--live-rl-recover','rl_resume')]:
            self.assertIn(flag,build_command(action,DEFAULTS).split())
            self.assertIn(flag+' session1',build_command(action,dict(DEFAULTS,**{key:'session1'})))
        self.assertNotIn('--live-limit',build_command('Recover RL',DEFAULTS))
