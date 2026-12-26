import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_pair_review import compare


class TestPairReview(unittest.TestCase):
    def test_rejects(self):
        a = np.zeros((300, 300, 3), np.uint8)
        self.assertEqual(compare(a, a)["status"], "abstain")
        self.assertEqual(compare(a, a[:200])["reason"], "dimension_mismatch")
        self.assertEqual(compare(a[:99], a[:99])["reason"], "too_small")

    def test_identity_and_change(self):
        a = np.random.default_rng(42).integers(0, 240, (400, 500, 3), dtype=np.uint8)
        self.assertEqual(compare(a, a)["boxes"], [])
        b = a.copy()
        b[180:220, 190:230] = 255
        x, y, u, v = compare(a, b)["boxes"][0]
        self.assertTrue(x < 210 < u and y < 200 < v)


if __name__ == "__main__":
    unittest.main()
