import unittest, shlex
from main_command_builder import DEFAULTS, build_command
class OnlineBuilderTests(unittest.TestCase):
    def test_scopes(self):
        for mode in ('incremental','epoch'):
            for scope in ('experts','fusion','both'):
                a=shlex.split(build_command('Online ensemble',dict(DEFAULTS,online_method=mode,online_scope=scope,ensemble_method='learned')))
                self.assertIn('--live-ensemble-online',a)
                self.assertEqual(a[a.index('--online-scope')+1],scope)
                self.assertEqual(a[a.index('--online-method')+1],mode)
                self.assertNotIn('--data',a)
    def test_individual_recovery(self):
        a=shlex.split(build_command('Online individual',dict(DEFAULTS,online_resume='session1',model_id='expert1')))
        self.assertIn('--live-online-recover',a); self.assertIn('session1',a); self.assertNotIn('expert1',a)
        self.assertNotIn('--ensemble-method',a)
    def test_invalid(self):
        for v in (dict(online_interval='2'),dict(online_learning_rate='nan'),dict(ensemble_method='mean',online_scope='both')):
            with self.assertRaises(ValueError): build_command('Online ensemble',dict(DEFAULTS,**v))
