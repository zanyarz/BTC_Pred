import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from framework.live import Engine,candles
class LiveTests(unittest.TestCase):
    def test_maturity_and_duplicate(self):
        model=lambda x,training: np.array([[0.01]]) if training is False else self.fail("Inference must disable training")
        cfg=SimpleNamespace(feature_set='basic',target='return',horizon=1)
        e=Engine(model,cfg,dict(features=['Open','High','Low','Close','Volume'],center=[0]*5,scale=[1]*5),dict(scale=1,center=0))
        f=pd.DataFrame(dict(Timestamp=[60],Open=[100],High=[100],Low=[100],Close=[100],Volume=[1]))
        r=e.predict(f); self.assertEqual(r['target_utc'],180); self.assertIsNone(e.predict(f)); self.assertEqual(e.mature(f),[])
        f.Timestamp=120; self.assertEqual(len(e.mature(f)),1); self.assertEqual(len(e.history),1)
    def test_gap(self):
        with self.assertRaises(ValueError): candles(60,120,lambda a,b:[dict(timestamp=60,open=1,high=1,low=1,close=1,volume=0)])
