import unittest
from types import SimpleNamespace
from collections import deque
import numpy as np
from framework.live import Engine,snapshot,restore
class RecoveryTests(unittest.TestCase):
    def test_roundtrip(self):
        e=Engine(None,None,None,None); e.last=120; e.pending={180:{'target_utc':180}}; e.history.append((.01,.02))
        state=snapshot(e,deque([{'actual':100}]),2,1,np.array([1.,2.,3.,4.]),{'model_id':'a'})
        f=Engine(None,None,None,None); recent,count,total,sums=restore(f,state,{'model_id':'a'})
        self.assertEqual(f.last,120); self.assertEqual(f.pending,e.pending); self.assertEqual(list(f.history),list(e.history)); self.assertEqual((count,total),(2,1)); self.assertEqual(len(recent),1); np.testing.assert_array_equal(sums,[1,2,3,4])
        with self.assertRaises(ValueError): restore(f,state,{'model_id':'b'})
