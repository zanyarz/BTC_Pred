import unittest
from types import SimpleNamespace as NS
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from framework.live import snapshot
from framework.live_ensemble import EnsembleEngine, run_live_ensemble
from framework.experiment import Experiment
from config import Config

class EnsembleResumeTests(unittest.TestCase):
    def test_resume_state(self):
        expert=NS(id='a',identity={'id':'a'})
        identity=dict(experts=[expert.identity],horizon=5,method='mean',strategy='architectural')
        engine=EnsembleEngine([expert],5,'mean',60,2)
        engine.last=100; engine.history.append(2); engine.pending[400]={'target_utc':400}
        state=snapshot(engine,deque(),3,1,np.array([1.,2.,3.,4.]),identity)
        state.update(native_pending=[{'target_utc':400}],native_stats={'a':[1,2.,3.]},observations=[],expired=1,chart_provider='Bitstamp')
        with TemporaryDirectory() as d:
            with Experiment(Config(),False,d) as run: folder=run.id
            with Experiment(Config(),False,d,resume_id=folder) as run:
                with patch('framework.live_ensemble.fetch_developing',side_effect=KeyboardInterrupt), patch('framework.live_ensemble.ask_analytics',return_value=False) as analytics, patch('framework.live_ensemble.ask_price_api',return_value=('Bitstamp','https://example.com','last')) as provider:
                    run_live_ensemble([expert],NS(horizon=5),run,60,2,'mean',d,plot=False,recovery=state,saved_config={'poll':5,'analytics':False})
                analytics.assert_called_once_with(False)
                self.assertEqual(provider.call_args.args[2],'Bitstamp')
                import json
                restored=json.loads((run.path/'live_state.json').read_text())
                for k in ('identity','last','pending','history','issued','matured','sums','native_pending','native_stats','expired'): self.assertEqual(restored[k],state[k])
            self.assertEqual(len([p for p in Path(d).iterdir() if p.is_dir()]),1)
