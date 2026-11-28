from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from train_value import TrainConfig, binary_metrics, fit


class TrainingTests(unittest.TestCase):
    def test_probability_metrics_ties_extremes_and_single_class(self):
        chance = binary_metrics(np.array([0, 1, 0, 1]), np.full(4, .5))
        self.assertAlmostEqual(chance['log_loss'], np.log(2))
        self.assertEqual((chance['brier'], chance['auc']), (.25, .5))
        perfect = binary_metrics(np.array([0, 1]), np.array([0., 1.]))
        self.assertEqual((perfect['auc'], perfect['accuracy'], perfect['brier']), (1., 1., 0.))
        self.assertEqual(sum(b['count'] for b in perfect['calibration']), 2)
        self.assertIsNone(binary_metrics([1, 1], [.1, .9])['auc'])
        self.assertAlmostEqual(binary_metrics([0], [1.], logits=[30.])['log_loss'], 30., places=10)
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [0., float('nan')])

    def test_early_stop_restores_best_validation_checkpoint_not_last_epoch(self):
        class FakeNetwork:
            def __init__(self, **kwargs):
                self.params = {'W0': np.array([0.], dtype=np.float32)}
            def loss_and_gradients(self, x, y, l2):
                return 0., {'W0': np.array([1.])}
            def predict_logits(self, x):
                # Labels all1: epoch2 gives the best prediction, later epochs deteriorate.
                p = {1:.7, 2:.9, 3:.8, 4:.75}[int(self.params['W0'][0])]
                return np.full(len(x), np.log(p / (1 - p)))
        class FakeAdam:
            def __init__(self, model, **kwargs):
                self.model = model
            def step(self, gradients):
                self.model.params['W0'] += 1
        data = SimpleNamespace(x=np.zeros((2,52)), y=np.ones(2))
        with patch('train_value.ValueNetwork', FakeNetwork), patch('train_value.Adam', FakeAdam):
            model, report = fit(data, data, TrainConfig(epochs=10, patience=2))
        self.assertEqual((report['selected_epoch'], report['epochs_run']), (2, 4))
        self.assertEqual(model.params['W0'][0], 2.)


if __name__ == '__main__':
    unittest.main()
