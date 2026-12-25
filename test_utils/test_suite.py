import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

@contextmanager
def suite_profiles():
    import yaml
    from config import load_config
    _, raw = load_config('main')
    base = yaml.safe_load(raw)
    with TemporaryDirectory() as tmp, patch('config.CONFIG_DIR', Path(tmp)):
        for name, depth in zip(('test_a', 'test_b', 'test_c'), (1, 2, 4)):
            (Path(tmp)/f'{name}.yaml').write_text(yaml.safe_dump(dict(base, blocks=depth)))
        yield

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
        for flags in (['--suite-configs','main'], ['--suite','--suite-configs','main','--config','main'], ['--suite','--suite-configs','missing_profile'], ['--suite-losses', 'mse'], ['--suite', '--suite-losses', 'unknown'], ['--suite', '--update-data']):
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
                self.assertEqual(invoke_child('main.py', [], root, 'abc', root).resolve(), (root / 'expected').resolve())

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

    def test_multi_config_cases(self):
        with suite_profiles():
            from argparse import Namespace
            from config import load_config
            from framework.suite import profile_cases
            profiles = [(Namespace(config=name, suite_features=None, suite_normalizations=None,
                                   suite_seeds=None, suite_losses=['mae']), load_config(name)[0])
                        for name in ('test_a','test_b','test_c')]
            cases = profile_cases(profiles)
            self.assertEqual([c[0].config for c in cases], ['test_a','test_b','test_c'])
            self.assertEqual([c[1].blocks for c in cases], [1,2,4])
            self.assertEqual([c[-1] for c in cases], ['mae']*3)

    def test_multi_config_builder(self):
        with suite_profiles():
            import shlex
            from main_command_builder import DEFAULTS, build_command
            args = shlex.split(build_command('Multi-config suite', dict(DEFAULTS, suite_configs='test_a test_b test_c', suite_losses='mae')))
            self.assertEqual(args, ['python','main.py','--suite','--suite-configs','test_a','test_b','test_c','--suite-losses','mae'])
            for invalid in ('test_a test_a','missing_profile'):
                with self.assertRaises(ValueError):
                    build_command('Multi-config suite', dict(DEFAULTS, suite_configs=invalid))

    def test_multi_config_cli_dispatch(self):
        with suite_profiles():
            import runpy, sys
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from unittest.mock import patch
            script = Path(__file__).resolve().parents[1] / 'main.py'
            with TemporaryDirectory() as tmp:
                argv = [str(script), '--suite', '--suite-configs', 'test_a', 'test_b', 'test_c',
                        '--suite-losses', 'mae', '--epochs', '20', '--warmup-epochs', '0',
                        '--experiment-dir', tmp]
                with patch.object(sys, 'argv', argv), patch('framework.suite.run_suite') as dispatch:
                    with self.assertRaises(SystemExit) as done:
                        runpy.run_path(str(script), run_name='__main__')
                    self.assertEqual(done.exception.code, 0)
                    profiles = dispatch.call_args.kwargs['profiles']
                    self.assertEqual([a.config for a,c in profiles], ['test_a','test_b','test_c'])
                    self.assertEqual([c.blocks for a,c in profiles], [1,2,4])
                    self.assertEqual([c.epochs for a,c in profiles], [20]*3)
                    self.assertEqual([a.suite_losses for a,c in profiles], [['mae']]*3)
