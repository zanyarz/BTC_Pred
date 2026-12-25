import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from test_utils import test_mae_analysis as sift
from main_command_builder import build_command, DEFAULTS

class SiftTests(unittest.TestCase):
    def test_builder(self):
        self.assertEqual(build_command('Experiment sifting', dict(DEFAULTS)), 'python main.py --sift')
        self.assertIn('--experiment-dir', build_command('Experiment sifting', dict(DEFAULTS, experiment_dir='other runs')))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, 'main.py', '--sift', '--experiment-dir', tmp], capture_output=True, text=True, input='1\n')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('GLOBAL VALIDATION LEADERBOARD (Mean Absolute Error)', result.stdout)
            result = subprocess.run([sys.executable, 'main.py', '--sift', '--suite'], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

    def test_retention_independent_of_suite_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            offline = root / 'offline'; offline.mkdir()
            for i in range(5):
                p = offline / f'run{i}'; p.mkdir()
                for name, data in {'config': {'train': True, 'horizon': 5}, 'status': {'status':'completed'}, 'training_summary': {'validation_price_mae': i+1, 'validation_persistence_mae': 10}, 'data_source': {'sha256':'same'}, 'partitions': {'validation': {'first_issue':1,'last_target':2,'shape':[1,1]}}}.items():
                    (p / (name+'.json')).write_text(json.dumps(data))
            folder = root/'_suites'; folder.mkdir()
            (folder/'suite_a_suite_plan.json').write_text('{}')
            (folder/'suite_a_suite_state.json').write_text('[]')
            status = folder/'suite_a_status.json'; status.write_text('{"status":"interrupted"}')
            self.assertEqual(len(sift.scan(root)[0]),5)
            with contextlib.redirect_stdout(io.StringIO()), patch('builtins.input', side_effect=['1','50','DELETE']):
                sift.main(root)
            self.assertEqual([r['path'].name for r in sift.scan(root)[0]], ['run0','run1'])
            self.assertTrue(folder.exists())
            self.assertEqual(status.read_text(), '{"status":"interrupted"}')
