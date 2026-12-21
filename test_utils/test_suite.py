import unittest
from framework.suite import grid, compare
class SuiteTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(grid(['relative','extended'],['standard','robust'],[42,43])),8)
    def test_comparison(self):
        base=dict(samples=10,first_issue=60,last_target=660,persistence_mae=5)
        self.assertEqual(compare([dict(base,mae=4),dict(base,mae=3)]).mae.tolist(),[3,4])
        with self.assertRaises(ValueError): compare([dict(base,mae=4),dict(base,mae=3,samples=9)])

    def test_loss_grid(self):
        from framework.losses import LOSS_NAMES
        cases = grid(['extended_price'], ['standard'], [42, 43], LOSS_NAMES)
        self.assertEqual(len(cases), 18)
        self.assertEqual({case[3] for case in cases}, set(LOSS_NAMES))
        self.assertEqual(len(grid(['extended_price'], ['standard'], [42], ['mse', 'mse'])), 1)

    def test_loss_builder(self):
        import shlex
        from main_command_builder import DEFAULTS, build_command
        args = shlex.split(build_command('Experiment suite', dict(DEFAULTS, suite_losses='mse huber')))
        i = args.index('--suite-losses')
        self.assertEqual(args[i+1:i+3], ['mse', 'huber'])
        self.assertIn('--suite', args)
        for invalid in ('mse mse', 'unknown'):
            with self.assertRaises(ValueError):
                build_command('Experiment suite', dict(DEFAULTS, suite_losses=invalid))

    def test_suite_cli(self):
        import subprocess, sys
        from pathlib import Path
        script = Path(__file__).resolve().parents[1] / 'main.py'
        for flags in (['--suite-losses', 'mse'], ['--suite', '--suite-losses', 'unknown'], ['--suite', '--update-data']):
            result = subprocess.run([sys.executable, str(script), *flags], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_child_receipt_ignores_concurrent_runs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import json
        from framework.suite import invoke_child
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def fake(cmd, check):
                for name in ('expected', 'unrelated'):
                    child = root / name
                    child.mkdir()
                    (child / 'status.json').write_text(json.dumps({'status':'completed'}))
                    (child / 'data_source.json').write_text(json.dumps({'sha256':'abc'}))
                Path(cmd[-1]).write_text(str(root / 'expected'))
            with patch('framework.suite.subprocess.run', side_effect=fake):
                self.assertEqual(invoke_child('main.py', [], root, 'abc', root), root / 'expected')

    def test_reserved_suite_reports(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from framework.suite import SuiteReport
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'experiments'
            with SuiteReport(root, 'run01') as first, SuiteReport(root, 'run01') as second:
                first.save('suite_plan.json', {'cases': 3})
                second.save('suite_plan.json', {'cases': 2})
                self.assertNotEqual(first.id, second.id)
                for i in range(3):
                    (root / f'model_{i}').mkdir()
            self.assertEqual(len([p for p in root.iterdir() if p.is_dir() and p.name != "_suites"]), 3)
            self.assertEqual(len(list((root / "_suites").glob('*_suite_plan.json'))), 2)
            self.assertFalse(list(root.glob("suite_*")))
            self.assertFalse(any(p.is_dir() for p in (root / "_suites").iterdir()))
            self.assertFalse((root.parent / 'suites').exists())
