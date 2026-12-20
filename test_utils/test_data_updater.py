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
