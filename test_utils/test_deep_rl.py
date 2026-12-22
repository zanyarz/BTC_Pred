import unittest
import numpy as np
import pandas as pd
from framework.deep_rl_models import load_rl_config
from framework.deep_trading_policy import decision_rows
from main_command_builder import build_command,DEFAULTS

class DeepRLTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(load_rl_config()['model'],'dqn_dense')
        with self.assertRaises(ValueError): load_rl_config(overrides={'batch_size':0})
    def test_decisions(self):
        frame=pd.DataFrame({'current':np.ones(100)},index=np.arange(100)*60)
        rows,cut=decision_rows(frame,5)
        self.assertEqual((len(rows),cut),(20,16))
        with self.assertRaises(ValueError): decision_rows(frame.drop(300),5)
    def test_builder(self):
        cmd=build_command('Offline Deep RL trading',DEFAULTS)
        self.assertIn('--offline-deep-trading-policy',cmd); self.assertNotIn('--rl-config',cmd)
        for action in ('Offline Deep RL trading','Online Deep RL trading'):
            self.assertNotIn('--rl-config',build_command(action,DEFAULTS))
            self.assertIn('--rl-config dqn02',build_command(action,dict(DEFAULTS,rl_config='dqn02')))

    def test_classical_builder(self):
        self.assertIn("--offline-trading-policy", build_command("Offline classical RL trading", DEFAULTS))

    def test_architecture_dispatch(self):
        from framework.architecture_registry import list_models, get_builder
        from architectures.dqn_dense import build_model
        self.assertIn('dqn_dense', list_models(deep_rl=True))
        self.assertNotIn('dqn_dense', list_models())
        self.assertIs(get_builder('dqn_dense', deep_rl=True), build_model)
        with self.assertRaises(ValueError): get_builder('dqn_dense')
        with self.assertRaises(ValueError): load_rl_config(overrides={'model':'attention'})
        with self.assertRaises(ValueError): load_rl_config(overrides={'model':'unknown'})

    def test_dense_runtime(self):
        from framework.deep_rl_models import build_model
        cfg=load_rl_config()
        model=build_model(5,cfg)
        self.assertEqual(model.output_shape,(None,3))
        self.assertEqual([layer.units for layer in model.layers],[128,64,3])
        self.assertEqual(tuple(model(np.zeros((2,5),dtype='float32')).shape),(2,3))
