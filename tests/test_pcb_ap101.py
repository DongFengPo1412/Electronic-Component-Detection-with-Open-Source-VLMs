from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_ap101 import evaluate


class TestAP(unittest.TestCase):
    def test_half_and_duplicate(self):
        t = {"label": "x", "bbox": [0, 0, 2, 2]}
        p = dict(t, score=.5, bbox=[0, 0, 1, 2])
        r = evaluate({"b": [p, p]}, {"b": [t, t, t]}, ["x", "y"], ["b"])
        self.assertEqual(r["x"][50], (67/101, 2, 2, 3))
        self.assertEqual(r["x"][55], (0., 0, 2, 3))
        self.assertEqual(r["y"][50], (None, 0, 0, 0))
        self.assertEqual(evaluate({"b": [p, p]}, {"b": [t]}, ["x"], ["b"])["x"][50],
                         (1., 1, 2, 1))

    def test_tie_different_boards(self):
        p = {"label": "x", "bbox": [0, 0, 10, 10], "score": .4}
        d = {"b": [p], "a": [p]}
        g = {"b": [], "a": [p]}
        for order, expected in [(["a", "b"], 1.), (["b", "a"], .5)]:
            self.assertEqual(evaluate(d, g, ["x"], order)["x"][95][0], expected)

    def test_rerank_and_reject(self):
        p = {"label": "x", "bbox": [0, 0, 10, 10], "score": .4}
        q = dict(p, score=.9, bbox=[0, 0, 7, 10])
        result = evaluate({"b": [p, q]}, {"b": [p]}, ["x"], ["b"])
        self.assertEqual(result["x"][70][0], 1.)
        self.assertEqual(result["x"][75][0], .5)
        for bad in [dict(p, score=float("nan")), dict(p, label="z"),
                    dict(p, bbox=[1, 2, 0, 3])]:
            with self.assertRaises(ValueError):
                evaluate({"b": [bad]}, {"b": []}, ["x"], ["b"])
        with self.assertRaises(ValueError):
            evaluate({"b": []}, {}, ["x"], ["b"])


if __name__ == "__main__":
    unittest.main()
