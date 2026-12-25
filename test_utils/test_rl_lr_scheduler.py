import json
import unittest
from framework.rl_lr_scheduler import ReinforcementLR, FACTORS

class ReinforcementLRTests(unittest.TestCase):
    def test_symmetry(self):
        for a,b in zip(FACTORS,reversed(FACTORS)):
            self.assertAlmostEqual(a*b,1.)
    def test_hold_and_delayed_credit(self):
        c=ReinforcementLR(.001,.000001,.002,epsilon=0)
        self.assertEqual(c.step(2.,.001),.001)
        self.assertEqual(c.agent.updates,0)
        self.assertEqual(c.step(1.,.001),.001)
        self.assertEqual(c.agent.updates,1)
    def test_bounds_and_recovery(self):
        c=ReinforcementLR(.001,.000001,.002,epsilon=1)
        lr=.001
        for i in range(100):
            lr=c.step(1/(i+1),lr)
            self.assertTrue(.000001<=lr<=.002)
        restored=ReinforcementLR(.001,.000001,.002,epsilon=1,state=json.loads(json.dumps(c.dump())))
        self.assertEqual(c.step(.01,lr),restored.step(.01,lr))
        self.assertEqual(c.dump(),restored.dump())
    def test_independent_agents(self):
        a=ReinforcementLR(.001,.000001,.002)
        b=ReinforcementLR(.001,.000001,.002)
        a.step(2.,.001); a.step(1.,.001)
        self.assertEqual(b.agent.updates,0)
    def test_invalid(self):
        with self.assertRaises(ValueError): ReinforcementLR(.001,.000001,.002,[0,1])
        with self.assertRaises(ValueError): ReinforcementLR(.001,.000001,.002,[.5,2])

    def test_generation_credit(self):
        from framework.online_scheduler import initial, reinforcement_advance, DEFAULTS
        s=initial(1e-5); o=dict(DEFAULTS,online_lr_window=2)
        settings=dict(factors=FACTORS,seed=42,alpha=.1,epsilon=0)
        reinforcement_advance(s,{'0':[2,2.,4.]},1e-5,o,settings,1)
        self.assertEqual(s['rl_start_generation'],1)
        reinforcement_advance(s,{'0':[10,10.,10.]},1e-5,o,settings,2)
        self.assertEqual(s['reinforcement']['agent']['updates'],0)
        reinforcement_advance(s,{'1':[2,1.,4.]},1e-5,o,settings,3)
        self.assertEqual(s['reinforcement']['agent']['updates'],1)
