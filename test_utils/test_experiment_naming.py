import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from config import Config
from framework.experiment import Experiment, allocate_id
from framework.registry import creation_key
from framework.suite import SuiteReport

class NamingTests(unittest.TestCase):
    def test_concurrent_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ThreadPoolExecutor(max_workers=8) as pool:
                ids = list(pool.map(lambda _: allocate_id(tmp, 'run14'), range(24)))
            self.assertEqual(set(ids), {f'run14_{i:03d}' for i in range(1,25)})
    def test_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Experiment(Config(), True, tmp, train=True, exp_name='run14') as first: pass
            with Experiment(Config(), True, tmp, train=True, parent_id=first.id) as second: pass
            with Experiment(Config(), True, tmp, train=True, parent_id=second.id) as third: pass
            self.assertEqual([first.id,second.id,third.id], ['run14_001','run14_001_r01','run14_001_r02'])
            self.assertEqual(json.loads((third.path/'config.json').read_text())['parent_id'],second.id)
            self.assertGreater(creation_key(third.path),creation_key(first.path))
    def test_legacy_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=Path(tmp)/'20261221T000000_run14_extended_price_standard_12345678'; old.mkdir()
            (old/'config.json').write_text(json.dumps({'exp_name':'run14'}))
            with Experiment(Config(),True,tmp,train=True,parent_id=old.name) as new: pass
            self.assertTrue(new.id.startswith('run14_legacy_'))
            self.assertTrue(old.is_dir())
    def test_suite_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            with SuiteReport(tmp,'research') as a, SuiteReport(tmp,'research') as b:
                self.assertEqual((a.id,b.id),('suite_research_001','suite_research_002'))
