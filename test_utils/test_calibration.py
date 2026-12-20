import unittest
import numpy as np
from framework.calibration import calibrate

class CalibrationTests(unittest.TestCase):
    def test_maturity_and_future_invariance(self):
        t=np.arange(30)*60; c=np.full(30,100.); p=c+1; a=c+2
        r=calibrate(t,t+180,c,a,p,10,2)
        self.assertEqual(r['matured_count'][2],0)
        self.assertEqual(r['matured_count'][4],2)
        self.assertAlmostEqual(r['bias_corrected'][4],102)
        a[15:]=500
        q=calibrate(t,t+180,c,a,p,10,2)
        for k in r: np.testing.assert_array_equal(r[k][:18],q[k][:18])
    def test_invalid(self):
        with self.assertRaises(ValueError): calibrate([0],[0],[1],[1],[1])
