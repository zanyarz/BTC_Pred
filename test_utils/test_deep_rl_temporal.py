import unittest
import numpy as np
from framework.deep_rl_models import load_rl_config
from framework.deep_rl_state import make_state, state_shape

class TemporalDQNTests(unittest.TestCase):
    def test_state(self):
        x=np.arange(24,dtype=np.float32).reshape(8,3)
        cfg=load_rl_config('dqn02',{'lookback':4})
        s=make_state(x[:6],-1,cfg)
        np.testing.assert_array_equal(s[:,:3],x[2:6])
        np.testing.assert_array_equal(s[:,3],-np.ones(4))
        with self.assertRaises(ValueError): make_state(x[:2],0,cfg)
        self.assertEqual(state_shape(4,cfg),(4,4))
        self.assertEqual(make_state(x,0,load_rl_config()).shape,(4,))

    def test_training(self):
        from framework.deep_rl_agent import DeepAgent
        for i in range(2,6):
            with self.subTest(profile=i):
                cfg=load_rl_config(f'dqn{i:02}',dict(lookback=4,hidden_dims=[8,4],heads=2,key_dim=4,batch_size=2,replay_warmup=2))
                agent=DeepAgent(4,cfg)
                s=make_state(np.ones((4,3)),0,cfg)
                self.assertEqual(agent.model.input_shape,(None,4,4))
                self.assertEqual(agent.model.output_shape,(None,3))
                agent.observe(s,0,1.,s,False)
                self.assertTrue(np.isfinite(agent.observe(s,1,1.,s,True)))
                self.assertEqual(agent.updates,1)
