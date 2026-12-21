import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch
import subprocess
from config import Config
from framework.registry import discover, digest
from framework.suite import invoke_child, ChildFailed, SuiteReport, read

class FailedRecoveryTests(unittest.TestCase):
    def test_failed_checkpoint_discovery(self):
        cfg = Config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root/'failed_001'; p.mkdir()
            for name, value in [('config', asdict(cfg)), ('status', {'status':'failed'}), ('preprocessing', {'features':['x'],'center':[0],'scale':[1],'target':cfg.target,'normalization':cfg.normalization,'horizon':cfg.horizon}), ('target_scaling', {'scale':1,'center':0,'target':cfg.target})]:
                (p/(name+'.json')).write_text(json.dumps(value,default=str))
            names = ('latest.keras','best.keras','training_history.csv')
            for name in names: (p/name).write_text('checkpoint')
            (p/'training_state.json').write_text(json.dumps({'sha256':{n:digest(p/n) for n in names}}))
            self.assertEqual(discover(root,cfg), [])
            self.assertEqual(discover(root,cfg,resume=True), [p])
            (p/'latest.keras').write_text('corrupt')
            self.assertEqual(discover(root,cfg,resume=True), [])

    def test_child_failure_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); child = root/'failed_001'; child.mkdir()
            (child/'status.json').write_text(json.dumps({'status':'failed','error':'NaN'}))
            def fail(cmd, check):
                Path(cmd[-1]).write_text(str(child))
                raise subprocess.CalledProcessError(1,cmd)
            with patch('framework.suite.subprocess.run',side_effect=fail):
                with self.assertRaises(ChildFailed) as caught:
                    invoke_child('main.py',[],root,'abc',root)
            self.assertEqual(caught.exception.child,child)
            self.assertEqual(str(caught.exception),'NaN')
            with SuiteReport(root,'failure') as report:
                report.failures = 1
            self.assertEqual(read(report.file('status.json'))['status'],'completed_with_failures')
