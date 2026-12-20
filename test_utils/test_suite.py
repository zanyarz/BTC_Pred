import unittest
from framework.suite import grid, compare
class SuiteTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(grid(['relative','extended'],['standard','robust'],[42,43])),8)
    def test_comparison(self):
        base=dict(samples=10,first_issue=60,last_target=660,persistence_mae=5)
        self.assertEqual(compare([dict(base,mae=4),dict(base,mae=3)]).mae.tolist(),[3,4])
        with self.assertRaises(ValueError): compare([dict(base,mae=4),dict(base,mae=3,samples=9)])
