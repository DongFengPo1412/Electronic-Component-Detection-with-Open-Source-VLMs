"""Numerical and alignment controls on synthetic arrays only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_rare import associate, classify, overlap, refine, training_weights


class TestRare(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(6), [5, 4, 3, 3, 2, 1])
        self.g = np.arange(18) % 3

    def test_mass(self):
        w = training_weights(self.y, self.g, True)
        np.testing.assert_allclose(np.bincount(self.y, weights=w), np.full(6, 3.))
        self.assertAlmostEqual(w[2] / w[0], np.sqrt(2))
        self.assertRaises(ValueError, training_weights, self.y[:-1], self.g[:-1], True)

    def test_primal_and_holdout(self):
        rng = np.random.default_rng(6)
        towers = [(rng.normal(size=(18, k)), rng.normal(size=(13, k))) for k in (5, 7, 9)]
        xs, qs = [], []
        for x, q in towers:
            m, s = x.mean(0), x.std(0)
            for matrix, out in ((x, xs), (q, qs)):
                u = (matrix - m) / s
                out.append(u / np.linalg.norm(u, axis=1)[:, None])
        x, q = (np.column_stack([*v, np.full(len(v[0]), np.sqrt(3))]) / np.sqrt(3)
                for v in (xs, qs))
        w = training_weights(self.y, self.g, True)
        penalty = np.eye(x.shape[1])
        penalty[-1, -1] = 0
        ident = np.eye(6)[self.y]
        coef = np.linalg.solve(x.T @ (x*w[:, None]) + penalty, x.T @ (ident*w[:, None]))
        got = classify(towers, self.y, self.g, True)
        np.testing.assert_array_equal(got, (q @ coef).argmax(1))
        packed = [(u, np.vstack([z, z[:1]*1e6])) for u, z in towers]
        np.testing.assert_array_equal(got, classify(packed, self.y, self.g, True)[:-1])

    def test_no_variance_and_no_label_mutation(self):
        tower = [(np.zeros((18, 2)), np.ones((2, 2)))]
        before = self.y.copy()
        a = classify(tower, self.y, self.g, True, True)
        np.testing.assert_array_equal(self.y, before)
        np.testing.assert_array_equal(a, classify(tower, self.y, self.g, True, True))
        tower[0][1][0, 0] = np.nan
        self.assertRaises(ValueError, classify, tower, self.y, self.g)

    def test_assignment(self):
        a = [0, 0, 10, 10]
        b = [0, 0, 5, 10]
        self.assertEqual(associate([a, a], [b]), {0: 0})
        self.assertEqual(associate([a, b], [b]), {1: 0})
        self.assertEqual(associate([a, a], [b, b]), {0: 0, 1: 1})
        self.assertRaises(ValueError, overlap, [a], [[0, 0, 0, 5]])

    def test_cross_architecture(self):
        a = [[0, 0, 10, 10]]
        b = [[1, 0, 11, 10]]
        c = [[2, 0, 12, 10]]
        d = [[3, 0, 13, 10]]
        z = [[], [], []]
        np.testing.assert_equal(refine(a, [c, c, c], z)[0], a)
        np.testing.assert_equal(refine(a, [b, c, []], [d, [], []])[0], [[1.5, 0, 11.5, 10]])
        self.assertEqual(refine([], z, z)[0].shape, (0, 4))
        self.assertRaises(ValueError, refine, a, z, [])


if __name__ == "__main__":
    unittest.main()
