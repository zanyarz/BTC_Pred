import unittest,json
from framework.rl_agent import Agent,ForecastPolicy
from framework.trading_env import TradingEnv

class RLTests(unittest.TestCase):
    def test_delayed_reward_and_restore(self):
        p=ForecastPolicy(epsilon=0)
        row=dict(current=100.,predicted=101.)
        p.issue(row); self.assertEqual(p.agent.updates,0)
        p.mature(row,102.); self.assertEqual(p.agent.updates,1)
        q=ForecastPolicy(epsilon=0,state=json.loads(json.dumps(p.agent.dump())))
        self.assertEqual(q.agent.dump(),p.agent.dump())
    def test_correction_bound(self):
        p=ForecastPolicy(epsilon=0,cap=.002); p.agent.values('0')[2]=1
        row=p.issue(dict(current=100.,predicted=100.)); self.assertAlmostEqual(row['predicted'],100.2)
    def test_ensemble_selection(self):
        p=ForecastPolicy(count=2,epsilon=0); p.agent.values('0')[4]=1
        row=p.issue(dict(current=100.,predicted=100.),[99.,102.],[1,2],2)
        self.assertAlmostEqual(row['predicted'],102.)
    def test_trade_costs_and_direction(self):
        e=TradingEnv([100,100,110,120],fee_bps=10,slippage_bps=0,funding_bps=0)
        _,r,_=e.step(1); self.assertAlmostEqual(r,9.9)
        _,_,done=e.step(1); self.assertTrue(done); self.assertEqual(e.position,0)
    def test_drawdown(self):
        e=TradingEnv([100,100,70,80],drawdown_limit=.1)
        self.assertTrue(e.step(1)[2]); self.assertEqual(e.position,0)
    def test_q_update(self):
        a=Agent(3,alpha=1,epsilon=0); a.update('s',1,2); self.assertEqual(a.choose('s'),1)
