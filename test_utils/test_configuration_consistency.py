import argparse
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from config import Config, load_config, parser_defaults, list_configs
from framework.live import configured_display
from framework.online_learning import completed_cutoff, choose_scope
from framework.rl_agent import ForecastPolicy
from framework.deep_trading_policy import decision_rows
import pandas as pd

class ConfigurationConsistencyTests(unittest.TestCase):
    def test_profiles(self):
        for name in list_configs():
            cfg,raw=load_config(name)
            self.assertIsNone(cfg.rl_trade_minutes)
            self.assertIn('# rl_trade_minutes:',raw)
            self.assertEqual(cfg.live_poll_seconds,5)
    def test_cli_yaml_precedence(self):
        with tempfile.TemporaryDirectory() as d, patch('config.CONFIG_DIR',Path(d)):
            p=Path(d)/'custom.yaml'; p.write_text('rl_trade_minutes: 15\nfusion_loss: mae\nanalytics_dashboard: true\nensemble_models: [a,b]\n')
            cfg,_=load_config('custom')
            parser=argparse.ArgumentParser(); parser.add_argument('--rl-trade-minutes',type=int); parser.set_defaults(**parser_defaults(cfg))
            self.assertEqual(parser.parse_args([]).rl_trade_minutes,15)
            self.assertEqual(parser.parse_args(['--rl-trade-minutes','5']).rl_trade_minutes,5)
            self.assertEqual(cfg.fusion_loss,'mae'); self.assertTrue(cfg.analytics_dashboard); self.assertEqual(cfg.ensemble_models,['a','b'])
            p.write_text('rl_trade_minutes: 0\n')
            with self.assertRaises(ValueError): load_config('custom')
    def test_missing_interval_all_modes(self):
        root=Path(__file__).resolve().parents[1]
        for mode in ('offline-trading-policy','online-trading-policy','offline-deep-trading-policy','online-deep-trading-policy'):
            result=subprocess.run([sys.executable,str(root/'main.py'),'--config','main_offline','--'+mode],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,text=True)
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertIn('Missing required configuration: rl_trade_minutes',result.stderr)
    def test_display(self):
        with patch('builtins.input',side_effect=AssertionError('Unexpected prompt')):
            self.assertEqual(configured_display(Config(),True)[1][0],'Coinbase')
            self.assertEqual(configured_display(Config(analytics_dashboard=True,live_price_provider='bitstamp'),True)[0],True)
            self.assertEqual(configured_display(Config(),True,'Bitstamp',True)[0],True)
    def test_scope(self):
        self.assertEqual(choose_scope('mean'),'experts')
        with self.assertRaisesRegex(ValueError,'online_scope'): choose_scope('learned')
        with patch('builtins.input',return_value='2'): self.assertEqual(choose_scope('learned',interactive=True),'fusion')
    def test_timing_and_split(self):
        self.assertNotEqual(completed_cutoff(1204,5),completed_cutoff(1204,2))
        rows=pd.DataFrame({'current':range(20)},index=range(0,1200,60))
        self.assertEqual(decision_rows(rows,1,.6)[1],12)
    def test_bandit_threshold(self):
        policy=ForecastPolicy(threshold=.01)
        row=policy.issue({'current':100,'predicted':100.5})
        self.assertEqual(row['rl_state'],'0'); self.assertEqual(policy.agent.gamma,0.)
