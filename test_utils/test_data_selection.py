import json
import tempfile
import unittest
from pathlib import Path
from framework.data_selection import latest_dataset, model_dataset

class SelectionTests(unittest.TestCase):
    def test_latest(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'btcusd_1-min_data.csv'; base.touch()
            self.assertEqual(latest_dataset(base),base)
            folder=base.parent/'snapshots'; folder.mkdir()
            newer=folder/'btcusd_1-min_120_b.csv'; newer.touch()
            older=folder/'btcusd_1-min_60_a.csv'; older.touch()
            (folder/'unrelated.csv').touch()
            self.assertEqual(latest_dataset(base),newer)
            nested=folder/'snapshots'; nested.mkdir()
            newest=nested/'btcusd_1-min_180_c.csv'; newest.touch()
            self.assertEqual(latest_dataset(base),newest)
    def test_model_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); path=root/'original.csv'; path.touch()
            (root/'data_source.json').write_text(json.dumps({'path':str(path)}))
            self.assertEqual(model_dataset(root),path)
            path.unlink()
            with self.assertRaises(FileNotFoundError): model_dataset(root)
