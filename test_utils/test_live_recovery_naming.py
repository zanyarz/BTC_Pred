import ast
import tempfile
import unittest
from pathlib import Path
from config import Config
from framework.experiment import Experiment


class LiveRecoveryNamingTests(unittest.TestCase):
    def test_all_mode_names_and_custom_name_survive_recovery(self):
        modes = [('live','live'), ('online','online'), ('ensemble','ensemble'),
                 ('ensemble','ensemble_online'), ('live','adaptive'),
                 ('online','online_adaptive'), ('ensemble','ensemble_adaptive'),
                 ('ensemble','test_online_ensemble-RL')]
        with tempfile.TemporaryDirectory() as root:
            for category, name in modes:
                with self.subTest(name=name):
                    with Experiment(Config(), False, root, category=category, exp_name=name) as first:
                        first.save('checkpoint.json', {'generation': 3})
                    original = (first.path/'config.json').read_bytes()
                    for _ in range(2):
                        with Experiment(Config(), False, root, category=category, exp_name='ignored', resume_id=first.id) as resumed:
                            self.assertEqual(resumed.path.resolve(), first.path.resolve())
                            self.assertEqual(resumed.exp_name, name)
                            self.assertEqual((resumed.path/'config.json').read_bytes(), original)
                            self.assertTrue((resumed.path/'checkpoint.json').exists())
                    with Experiment(Config(), False, root, category=category, exp_name=name) as fresh:
                        self.assertEqual(fresh.id, name+'_002')

    def test_dispatch_passes_recovery_id(self):
        tree = ast.parse((Path(__file__).resolve().parents[1]/'main.py').read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'Experiment']
        for category, expected in [('live','args.live_resume'), ('online','args.online_resume'), ('ensemble','args.online_resume')]:
            matches = []
            for call in calls:
                kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
                if kw.get('category') == repr(category) and 'adaptive' in kw.get('exp_name',''):
                    matches.append(kw.get('resume_id'))
            self.assertEqual(matches, [expected])
