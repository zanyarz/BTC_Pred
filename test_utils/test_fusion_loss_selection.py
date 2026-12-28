import unittest
from unittest.mock import patch
from framework.losses import choose_fusion_loss, FUSION_LOSS_NAMES

class FusionLossSelection(unittest.TestCase):
    def test_noninteractive(self):
        with patch('builtins.input', side_effect=AssertionError('unexpected prompt')):
            self.assertEqual(choose_fusion_loss(False), 'mse')
    def test_default(self):
        with patch('builtins.input', return_value=''):
            self.assertEqual(choose_fusion_loss(True), 'mse')
    def test_all_losses(self):
        for i, name in enumerate(FUSION_LOSS_NAMES, 1):
            with patch('builtins.input', side_effect=['y', str(i)]), patch('builtins.print'):
                self.assertEqual(choose_fusion_loss(True), name)
    def test_invalid_retry(self):
        with patch('builtins.input', side_effect=['yes','0','abc','9']), patch('builtins.print'):
            self.assertEqual(choose_fusion_loss(True), 'cauchy')
