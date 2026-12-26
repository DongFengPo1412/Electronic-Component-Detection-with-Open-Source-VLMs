"""Compare the readout's dual solve with a direct weighted least-squares fit."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_readout import train_head, classify, training_scale


class TestReadout(unittest.TestCase):
    def test_primal(self):
        rng = np.random.default_rng(2601)
        y = np.repeat(np.arange(6), [11, 3, 4, 2, 1, 9])
        x = rng.normal(size=(len(y), 15))
        head = train_head(x, y)
        centered = x - x.mean(0)
        z = centered / np.linalg.norm(centered, axis=1, keepdims=True)
        design = np.column_stack([z, np.ones(len(y))])
        weights = len(y) / (6 * np.bincount(y)[y])
        penalty = np.eye(design.shape[1])
        penalty[-1, -1] = 0
        expected = np.linalg.solve((design.T * weights) @ design + penalty,
                                   (design.T * weights) @ np.eye(6)[y])
        actual = np.vstack([head["coef"], head["bias"]])
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_array_equal(classify(x, head), (design @ expected).argmax(1))
        np.testing.assert_array_equal(classify(x[:1], head), classify(x, head)[:1])

    def test_fit_scale_only_on_train(self):
        mu, inv = training_scale([[1, 7], [5, 7]])
        np.testing.assert_allclose(mu, [3, 7])
        np.testing.assert_allclose(inv, [.5, 0])
        np.testing.assert_allclose(([13, -250] - mu) * inv, [5, 0])

    def test_center_and_ties(self):
        x = np.zeros((6, 4))
        pred = classify(x, train_head(x, np.arange(6)))
        np.testing.assert_array_equal(pred, np.zeros(6))

    def test_balanced_nonzero(self):
        x = np.eye(6)
        y = np.arange(6)
        np.testing.assert_array_equal(classify(x, train_head(x, y)), y)


if __name__ == "__main__":
    unittest.main()
