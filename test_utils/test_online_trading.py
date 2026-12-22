import unittest
import threading
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
from pathlib import Path
import json
import numpy as np
import pandas as pd
from framework.online_trading_policy import settle, completed_frame, observation, run_online_trading
from framework.trading_env import TradingEnv
from main_command_builder import build_command, DEFAULTS

class OnlineTradingTests(unittest.TestCase):
    def test_reward_matches_existing_environment(self):
        settings=dict(minutes=1,fee_bps=5.,slippage_bps=2.,funding_bps=1.,drawdown_limit=.1)
        env=TradingEnv([99,100,101,102,103],**settings)
        account=dict(equity=1.,peak=1.,position=0,done=False)
        for a,p,q in [(1,100,101),(2,101,102)]:
            _,r,_=env.step(a)
            self.assertAlmostEqual(settle(account,a,p,q,settings),r)
            self.assertAlmostEqual(account['equity'],env.equity)
    def test_gap_reconciliation(self):
        from framework.online_trading_policy import reconcile_gap
        accounts={'rl':dict(equity=1.,peak=1.,position=0,done=False)}
        settings=dict(minutes=5,fee_bps=5.,slippage_bps=2.,funding_bps=8.,drawdown_limit=.5)
        rows=reconcile_gap(accounts,(100,None,{'rl':1}),0,900,110,settings)
        self.assertAlmostEqual(accounts['rl']['equity'],1.1-.0007-.0008*15/480)
        self.assertEqual(rows[0]['missed_boundaries'],2)
        self.assertEqual(accounts['rl']['position'],1)
    def test_drawdown(self):
        a=dict(equity=1.,peak=1.,position=0,done=False)
        settle(a,1,100,80,dict(minutes=1,fee_bps=5,slippage_bps=2,funding_bps=1,drawdown_limit=.1))
        self.assertTrue(a['done']); self.assertEqual(a['position'],0)
    @staticmethod
    def fetch(start,end):
        t=np.arange(start,end+1,60); p=100+t/60000
        return pd.DataFrame(dict(Timestamp=t,Open=p,High=p,Low=p,Close=p,Volume=1.))
    def test_completed_features(self):
        f=completed_frame(36000,5,self.fetch)
        self.assertEqual(f.Timestamp.iloc[-1],35940)
        price,ret,x=observation(f,5,'market',[])
        self.assertEqual(price,f.Close.iloc[-1]); self.assertEqual(len(x),4)
    def test_builder(self):
        for action,flag in [('Online classical RL trading','--online-trading-policy'),('Online Deep RL trading','--online-deep-trading-policy')]:
            cmd=build_command(action,dict(DEFAULTS,live_limit='3',no_live_plot=True))
            self.assertIn(flag,cmd); self.assertIn('--live-limit 3',cmd); self.assertIn('--no-live-plot',cmd)
    def test_classical_loop(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            run=SimpleNamespace(path=path,logger=Mock(),save=lambda name,data:(path/name).write_text(json.dumps(data)))
            args=SimpleNamespace(rl_trade_minutes=1,live_limit=1,rl_fee_bps=5.,rl_slippage_bps=2.,rl_funding_bps=1.,rl_drawdown_limit=.1,seed=42,rl_alpha=.1,rl_epsilon=.1,no_live_plot=True)
            serving_thread=threading.get_ident()
            worker_threads=[]
            def fetch_on_worker(end,minutes):
                worker_threads.append(threading.get_ident())
                return completed_frame(end,minutes,self.fetch)
            import time as real_time

            args.live_limit = 3

            clock = SimpleNamespace(now=36000.0)

            def simulated_sleep(seconds):
                real_time.sleep(0.01)

            def simulated_time():
                return clock.now

            def simulated_monotonic():
                return clock.now - 36000.0

            from framework.async_training import TrainingWorker

            class SimulatedWorker(TrainingWorker):
                def poll(self):
                    result = super().poll()
                    if result is not None:
                        if len(worker_threads) == 1:
                            clock.now = 36125.0
                        elif len(worker_threads) == 2:
                            clock.now = 36180.0
                    elif self.job is None and not worker_threads:
                        clock.now = 36065.0
                    return result

            fake_time = SimpleNamespace(
                time=simulated_time,
                monotonic=simulated_monotonic,
                sleep=simulated_sleep,
            )

            with patch('framework.online_trading_policy.time', fake_time), patch('framework.online_trading_policy.TrainingWorker', SimulatedWorker), patch('framework.online_trading_policy.completed_frame', side_effect=fetch_on_worker):
                run_online_trading(run,args)
            self.assertEqual(len(worker_threads),2)
            self.assertEqual(len(set(worker_threads)),1)
            self.assertNotIn(serving_thread,worker_threads)
            pointer=json.loads((path/'trading_latest.json').read_text())
            root=path/'trading_snapshots'
            self.assertEqual({p.name for p in root.iterdir()}, {pointer['generation'],pointer['previous']})
            state=json.loads((root/pointer['generation']/'state.json').read_text())
            self.assertEqual(state['agent']['updates'],1)
            self.assertIsNotNone(state['pending'])
            for name in ('trading_policy.json','deep_rl.keras','deep_rl_target.keras','deep_rl_state.json','deep_rl_replay.npz','online_trading_pending.json'):
                self.assertFalse((path/name).exists(),name)
            self.assertTrue((path/'trading_scores.csv').exists())
