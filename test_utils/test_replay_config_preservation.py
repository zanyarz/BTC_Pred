import unittest
from framework.deep_rl_agent import effective_replay_config


class ReplayConfigPreservationTests(unittest.TestCase):
    def test_preserves_configured_sizes(self):
        for bars in (4, 91, 1000):
            with self.subTest(bars=bars):
                cfg = dict(model='dqn_dense', replay_warmup=64, batch_size=64)
                result = effective_replay_config(cfg, bars)
                self.assertEqual(result, cfg)
                self.assertIsNot(result, cfg)

    def test_temporal_lookback_preserves_sizes(self):
        cfg = dict(model='dqn_lstm', lookback=16, replay_warmup=64, batch_size=32)
        self.assertEqual(effective_replay_config(cfg, 30), cfg)

    def test_existing_minimum_transition_guard(self):
        with self.assertRaises(ValueError):
            effective_replay_config(dict(model='dqn_dense'), 3)
