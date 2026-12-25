import tempfile
import unittest
from pathlib import Path
from config import Config
from framework.experiment import Experiment
from framework.data_updater import update_dataset
from framework.data_loader import load_data

class UpdateTests(unittest.TestCase):
    def test_snapshot_and_gap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'original.csv'
            original='Timestamp,Open,High,Low,Close,Volume\n60,1,1,1,1,0\n'
            source.write_text(original)
            def fetch(start,end):
                return [dict(timestamp=t,open=1,high=1,low=1,close=1,volume=0) for t in range(start,end+1,60)]
            with Experiment(Config(data_path=source),False,root/'runs') as run:
                dest=update_dataset(source,run,0,fetch,240)
            self.assertEqual(len(load_data(dest,None)),3)
            self.assertEqual(source.read_text(),original)
            with self.assertRaises(ValueError):
                with Experiment(Config(data_path=source),False,root/'runs') as run:
                    update_dataset(source,run,0,lambda a,b:fetch(a,b)[:1],240)
            self.assertEqual(source.read_text(),original)

    def test_fine_tune_refresh_in_revision(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / 'original.csv'
            source.write_text('Timestamp,Open,High,Low,Close,Volume\n60,1,1,1,1,0\n')
            cfg = Config(data_path=source)
            runs = root / 'experiments'
            with Experiment(cfg, False, runs, category='offline', exp_name='model') as parent:
                parent.fingerprint()
            def fetch(start, end):
                return [dict(timestamp=t, open=1, high=1, low=1, close=1, volume=0) for t in range(start,end+1,60)]
            def updater(source, run, buffer):
                return update_dataset(source, run, buffer, fetch, 240)
            with Experiment(cfg, True, runs, train=True, category='offline', parent_id=parent.id) as revision:
                updated = revision.refresh_training_dataset(0, updater=updater)
                revision.fingerprint()
                self.assertEqual(revision.cfg, updated)
                self.assertEqual(json.loads((revision.path/'config.json').read_text())['data_path'], str(updated.data_path))
                self.assertEqual(Path(json.loads((revision.path/'dataset_update_source.json').read_text())['path']).resolve(), source.resolve())
                self.assertEqual(json.loads((revision.path/'data_source.json').read_text())['path'], str(updated.data_path))
                self.assertTrue((revision.path/'dataset_update.json').is_file())
            self.assertEqual(sorted(p.name for p in (runs/'offline').iterdir()), [parent.id, revision.id])
            self.assertEqual(revision.id, parent.id+'_r01')
            self.assertEqual(json.loads((parent.path/'config.json').read_text())['data_path'], str(source))
