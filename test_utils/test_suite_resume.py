import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from argparse import Namespace
from unittest.mock import patch
from framework.suite import SuiteReport, run_suite
from framework.registry import digest
from config import Config
import json
import subprocess

class SuiteResumeTests(unittest.TestCase):
    def test_recovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'data.csv'
            source.write_text('data')
            cfg = Config(data_path=source, epochs=10)
            args = Namespace(config='main', suite_features=None, suite_normalizations=None,
                suite_seeds=[42,43], suite_losses=None, suite_calibrate=False,
                calibration_window=60, calibration_minimum=12, experiment_dir=root, days=365)
            calls = []
            def save(folder, name, value):
                (folder/name).write_text(json.dumps(value))
            def child(script, flags, expected_root, sha, receipt_root):
                calls.append(flags)
                receipt_root.mkdir(parents=True)
                if '--evaluate' in flags:
                    folder = expected_root / 'eval'
                elif '--resume' in flags:
                    self.assertEqual(flags[flags.index('--epochs')+1], '7')
                    folder = expected_root / 'second_r01'
                else:
                    folder = expected_root / ('first' if '--seed' in flags and flags[flags.index('--seed')+1]=='42' else 'second')
                folder.mkdir(parents=True)
                (receipt_root/'result.txt').write_text(str(folder))
                save(folder,'data_source.json',{'sha256':sha})
                save(folder,'status.json',{'status':'completed'})
                if folder.name=='second':
                    save(folder,'status.json',{'status':'interrupted'})
                    save(folder,'training_state.json',{'epoch':3})
                    raise KeyboardInterrupt()
                if '--evaluate' in flags:
                    save(folder,'evaluation.json',dict(samples=10,mae=4,persistence_mae=5,
                        mae_improvement_percent=20,direction_accuracy=.5,return_pearson=.1,return_amplitude_ratio=1))
                else:
                    save(folder,'partitions.json',{'validation':{'first_issue':60,'last_target':660}})
                return folder
            with patch('framework.suite.invoke_child',side_effect=child):
                with self.assertRaises(KeyboardInterrupt):
                    with SuiteReport(root,'demo') as run:
                        run_suite(args,cfg,run)
                original=run.id
                with SuiteReport(root,'demo',resume=True) as run:
                    run_suite(args,cfg,run)
                self.assertEqual(run.id,original)
                self.assertEqual(len(calls),5)
                self.assertEqual(json.loads(run.file('status.json').read_text())['status'],'completed')
                with SuiteReport(root,'demo',resume=True) as run:
                    run_suite(args,cfg,run)
                self.assertEqual(len(calls),5)

    def test_builder(self):
        from main_command_builder import DEFAULTS, build_command
        for action in ('Resume experiment suite', 'Resume multi-config suite'):
            self.assertEqual(build_command(action, dict(DEFAULTS)), 'python main.py --suite-resume')
            self.assertEqual(build_command(action, dict(DEFAULTS, exp_name='suite_50Ep_002')), 'python main.py --suite-resume --exp-name suite_50Ep_002')

    def test_native_crash_receipt(self):
        from framework.suite import invoke_child
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            child=root/'child'
            child.mkdir()
            (child/'status.json').write_text(json.dumps({'status':'running'}))
            receipt=root/'receipt'
            def crash(cmd, check):
                Path(cmd[-1]).write_text(str(child))
                raise subprocess.CalledProcessError(-11,cmd)
            with patch('framework.suite.subprocess.run',side_effect=crash):
                with self.assertRaises(subprocess.CalledProcessError):
                    invoke_child('main.py',[],root,'sha',receipt)
            self.assertTrue((receipt/'result.txt').exists())
            self.assertEqual(json.loads((child/'status.json').read_text())['status'],'interrupted')
