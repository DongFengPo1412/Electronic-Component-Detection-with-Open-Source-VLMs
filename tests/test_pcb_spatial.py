"""Synthetic guardrails for token ordering, within-cell collisions, labels and micro AP."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from pcb_spatial_audit import pooled, audit


class TestCounts(unittest.TestCase):
    def test_area(self):
        self.assertEqual(pooled([], 1), 0)
        self.assertIsNone(pooled([], 0))
        self.assertEqual(pooled([(.5, 1), (.5, 0)], 2), .25)
        self.assertEqual(pooled([(.5, 0), (.5, 1)], 2), .25)
        self.assertAlmostEqual(pooled([(.9,0),(.7,1),(.6,1)],3),4/9)

    def test_totals(self):
        audit(Path(__file__).resolve().parents[1]/'docs'/'development'/'spatial')


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'needs torch')
class TestLocality(unittest.TestCase):
    def test_packing(self):
        import torch
        from pcb_spatial import unfold_tokens, block_mean
        t = torch.arange(48.).view(-1,1)
        x = unfold_tokens(t, 4, 6)
        self.assertEqual(tuple(x.shape),(2,1,4,6))
        self.assertEqual(x[0,0,1].tolist(),[2,3,6,7,10,11])
        self.assertEqual(x[1,0,2].tolist(),[36,37,40,41,44,45])
        self.assertEqual(block_mean(x)[1,0,2,2].item(),41.5)
        with self.assertRaises(ValueError):
            unfold_tokens(t, 3, 4)

    def test_assignment(self):
        from pcb_spatial import targets
        y = targets([[(3,.5,.25,.125,.125),(1,.5,.25,.0625,.0625)]])
        self.assertEqual(y[0,8,16].tolist(),[1.,0.,0.,4.,4.,3.])
        self.assertEqual(y[...,0].sum().item(),1)

    def test_focus(self):
        from pcb_spatial import loss, targets
        import torch
        import math
        x = torch.zeros(1,4,4,11, requires_grad=True)
        for label in range(6):
            y = targets([[(label,.5,.25,.125,.125)]],4)
            diff = loss(x,y,torch.ones(6),True)-loss(x,y,torch.ones(6),False)
            self.assertAlmostEqual(diff.item(), .5*math.log(4) if 1<=label<=4 else 0, places=5)
        empty = loss(x, targets([[]],4), torch.ones(6),True)
        empty.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    @unittest.skipUnless(importlib.util.find_spec('torchvision') is not None, 'needs torchvision')
    def test_patch_coordinates(self):
        import torch
        from pcb_spatial import decode
        scores = torch.zeros(2,32,32,11)
        scores[...,0] = -12.
        scores[0,12,7,0] = scores[0,12,7,9] = 16.
        rows = decode(scores,256)
        self.assertEqual(rows[0][0][:4],[56.,96.,64.,104.])
        self.assertEqual(rows[0][0][-1],4.)
        self.assertEqual(rows[1],[])


if __name__ == '__main__':
    unittest.main()
