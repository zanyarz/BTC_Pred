import unittest
import numpy as np
from framework.evaluator import metrics
class EvaluationTests(unittest.TestCase):
    def test_perfect(self):
        c=np.full(120,100.); a=c+np.tile([-1,0,1],40)
        m=metrics(c,a,a)
        self.assertEqual(m['mae'],0); self.assertEqual(m['direction_accuracy'],1); self.assertEqual(m['mae_improvement_percent'],100)
    def test_persistence(self):
        c=np.full(120,100.); a=c+np.tile([-1,0,1],40)
        m=metrics(c,a,c)
        self.assertEqual(m['mae_improvement_percent'],0); self.assertIsNone(m['return_pearson']); self.assertEqual(m['mae_advantage_ci95'],[0,0])
    def test_flat(self):
        m=metrics([100],[100],[100]); self.assertIsNone(m['mae_improvement_percent'])
