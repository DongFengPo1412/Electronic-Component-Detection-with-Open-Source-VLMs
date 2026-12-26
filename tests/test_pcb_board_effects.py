import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pcb_board_effects import balanced_fit, classify, select_scale
from pcb_visual_scale import lag_features, predict_scale, train_scale
from pcb_family_audit import audit


class BoardTests(unittest.TestCase):
    def test_routes(self):
        row = dict(box=[0, 0, 10, 10], score=.75)
        small = dict(box=[0, 0, 1, 1], score=1.)
        self.assertEqual(select_scale([], []), 'base')
        self.assertEqual(select_scale([row], [row]), 'base')
        self.assertEqual(select_scale([small]*5, [row]), 'zoom')
        with self.assertRaises(ValueError):
            select_scale([], [dict(row, score=float('nan'))])

    def test_duplication(self):
        x = np.random.default_rng(10).normal(size=(12, 8))
        y = np.tile(np.arange(6), 2)
        names = np.repeat(['a', 'b'], 6)
        def result(ix):
            return classify(x, balanced_fit(x[ix], y[ix], names[ix], names[ix], 12))
        np.testing.assert_allclose(result(np.arange(12)), result(np.r_[0:12, 3]))
        with self.assertRaises(ValueError):
            balanced_fit(x, y, names, ['s']*12, 12)

    def test_scale(self):
        self.assertEqual(sum(lag_features(np.zeros((160, 160)))), 0.)
        with self.assertRaises(ValueError):
            lag_features(np.zeros((32, 32)))
        x = np.repeat([[1.], [2.]], 6, axis=1)
        model = train_scale(x, [-1, 1], ['f', 'f'])
        np.testing.assert_array_equal(predict_scale(x, model), [-1, 1])
        with self.assertRaises(ValueError):
            train_scale(x, [-1, 1], ['f', 'g'])

    def test_counts(self):
        self.assertEqual(audit(ROOT / 'docs/development/hardware'), (456, 48))
