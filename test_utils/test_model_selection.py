import unittest
from types import SimpleNamespace
from unittest.mock import patch
from framework.model_selection import choose_individual


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.experts = [SimpleNamespace(id=i, cfg=SimpleNamespace(horizon=5)) for i in ('a','b')]

    @patch('sys.stdin.isatty', return_value=True)
    @patch('builtins.input', side_effect=['bad','0','3','2'])
    def test_invalid_then_valid(self, prompt, tty):
        self.assertIs(choose_individual(self.experts), self.experts[1])
        self.assertEqual(prompt.call_count, 4)

    @patch('sys.stdin.isatty', return_value=True)
    @patch('builtins.input', return_value='')
    def test_default(self, prompt, tty):
        self.assertIs(choose_individual(self.experts), self.experts[0])

    @patch('sys.stdin.isatty', return_value=False)
    def test_noninteractive(self, tty):
        with self.assertRaisesRegex(ValueError, '--model-id'):
            choose_individual(self.experts)
        with self.assertRaisesRegex(ValueError, '--model-id'):
            choose_individual(self.experts[:1])

    def test_empty(self):
        with self.assertRaises(ValueError):
            choose_individual([])
