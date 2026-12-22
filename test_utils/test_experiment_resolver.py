import unittest, tempfile, json, argparse, shlex
from pathlib import Path
from framework.experiment_resolver import resolve, restore_online
from main_command_builder import build_command, DEFAULTS

class ResolverTests(unittest.TestCase):
    def test_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'run_12345678'; folder.mkdir(); (folder/'model.keras').touch()
            for ref in (folder.name,'12345678',str(folder)):
                self.assertEqual(resolve(root,ref,'model.keras'),folder.resolve())
            with self.assertRaises(ValueError): resolve(root,'12345678','online_latest.json')
            (root/'other_12345678').mkdir()
            with self.assertRaisesRegex(ValueError,'Ambiguous'): resolve(root,'12345678')
    def test_reserved_suite_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/"_suites"; folder.mkdir()
            (folder/"model.keras").touch()
            for ref in (folder.name, str(folder), "suites"):
                with self.assertRaises(ValueError): resolve(root,ref)
    def test_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/'model_abcd1234'; model.mkdir(); (model/'model.keras').touch(); (model/'config.json').write_text(json.dumps({'historical_days':7}))
            folder=root/'online_12345678'; folder.mkdir(); (folder/'online_latest.json').touch()
            settings=dict(experts=[dict(id=model.name)],method='individual',strategy=None,online_method='epoch',lr=0.00002,interval=5,scope='experts',horizon=15,window=60,minimum=12,days=[7])
            (folder/'online_config.json').write_text(json.dumps(settings))
            args=argparse.Namespace(experiment_dir=root,online_resume='12345678',online_method='incremental')
            restore_online(args,set()); self.assertTrue(args.live_online); self.assertEqual(args.model_id,model.name); self.assertEqual(args.online_method,'epoch'); self.assertEqual(args.horizon,15)
            args.online_method='incremental'
            with self.assertRaisesRegex(ValueError,'conflict'): restore_online(args,{'online_method'})
    def test_builder(self):
        for action in ('Load model','Resume training'):
            args=shlex.split(build_command(action,dict(DEFAULTS,model_id='abcd1234')))
            self.assertIn('--model-id',args); self.assertNotIn('--horizon',args)
        args=shlex.split(build_command('Recover online session',dict(DEFAULTS,online_resume='12345678')))
        self.assertIn('--live-online-recover',args); self.assertNotIn('--online-method',args)
