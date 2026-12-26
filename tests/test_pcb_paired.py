import csv
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pcb_paired_audit import decide, summarize
from pcb_paired_mask import board_mask, retained
from pcb_paired_loss import extra_loss


class Checks(unittest.TestCase):
    def setUp(self):
        with (ROOT / "docs/development/paired/paired_cells.csv").open(encoding="utf-8-sig") as f:
            self.rows = list(csv.DictReader(f))

    def test_panel(self):
        pool = summarize(self.rows)
        self.assertEqual(len(pool), 44)
        for seed, nfp in (("426",23), ("427",32)):
            row = pool["probe", "zoom", "T"+seed]
            self.assertEqual((row["gt"],row["rare_gt"],row["rare_hit"],row["fp"]), (79,17,3,nfp))
        issues = decide(self.rows)
        self.assertIn(("427", "B", "DSLR regression"), issues)
        self.assertTrue(any(m == "426" and "fp" in x for m, _, x in issues))

    def test_missing_and_duplicate(self):
        with self.assertRaises(ValueError):
            summarize(self.rows + self.rows[:1])
        with self.assertRaises(ValueError):
            decide([r for r in self.rows if r["image"] != "misc7"])

    def test_aux_gradient(self):
        pred = torch.zeros(2,32,32,11,requires_grad=True)
        ix, iy = torch.tensor([3,30]), torch.tensor([13,1])
        gt = torch.tensor([[.5,.5,1.,1.]]*2)
        val = extra_loss(pred, ix, iy, torch.tensor([3,4]), gt)
        self.assertAlmostEqual(val.item(), math.log(6)+.25*math.log(2), places=5)
        val.backward()
        self.assertEqual(torch.nonzero(pred.grad.abs().sum(-1)).tolist(), [[0,13,3],[1,1,30]])

    def test_mask(self):
        arr = np.full((80,90,3),255,dtype=np.uint8)
        self.assertTrue(board_mask(arr).all())
        arr[4:26,2:30] = 0
        arr[8:14,7:15] = 255
        arr[2:4,80:83] = 0
        mask = board_mask(arr)
        self.assertTrue(retained(mask,[8,8,10,10]))
        self.assertFalse(retained(mask,[80,2,82,4]))
        self.assertFalse(retained(mask,[-12,8,-6,10]))


if __name__ == "__main__":
    unittest.main()
