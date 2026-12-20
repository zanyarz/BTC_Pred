import unittest
from framework.live import lead_lag
class LiveDiagnosticsTests(unittest.TestCase):
    def test_exact_timestamp_alignment(self):
        rows=[dict(issue_utc=60*i,current=100,actual=100+i*i,predicted=100+i*i,bias_corrected=100+i*i,affine_corrected=100+i*i) for i in (1,2,4,7)]
        result=lead_lag(rows)['predicted']
        self.assertAlmostEqual(result['0'],1)
        self.assertIsNone(result['1'])
    def test_empty(self):
        self.assertEqual(lead_lag([]),{})
