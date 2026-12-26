import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pcb_package import balanced, supplement
from pcb_bank import bank_features
from pcb_paste import transform
from pcb_package_audit import compute, aggregate, records


class PackageTests(unittest.TestCase):
    def test_supplement(self):
        def rect(x, width, score=.5):
            return dict(box=[x,0,x+width,10], score=score)
        base = [rect(0,10)]
        self.assertEqual(supplement(base, [rect(7,10),rect(8,10),rect(12,33),
                                          rect(0,3),rect(20,32),rect(30,6,.49)], 1), [1,4])
        self.assertEqual(supplement([], [rect(0,64)], .5), [0])
        with self.assertRaises(ValueError):
            supplement([], [rect(0,0)], 1)

    def test_equal_source_mass(self):
        x = np.vstack([np.eye(6), np.eye(6)*2])
        y = np.arange(12)%6
        s = ['a']*6+['b']*6
        expected = balanced(x,y,s,x)
        seen = balanced(np.vstack([x,x[:1]]), np.r_[y,0], s+['a'], x)
        np.testing.assert_allclose(seen, expected, atol=1e-10)
        np.testing.assert_array_equal(seen.argmax(1), y)
        with self.assertRaises(ValueError):
            balanced(x[:5],y[:5],s[:5],x)

    def test_bank(self):
        x = np.vstack([np.eye(6)]*3)
        np.testing.assert_allclose(bank_features(np.eye(6),x,np.arange(18)%6),np.eye(6))
        with self.assertRaises(ValueError):
            bank_features(x,x[:-1],np.arange(17)%6)

    def test_training_geometry(self):
        im = Image.new('RGB', (100,100))
        bank = [[Image.new('RGB',(5+i,10))] for i in range(6)]
        for arm, expected in [('A',.4),('B',.1),('C',.1)]:
            image, t = transform(im, [[0,.5,.5,.4,.2]], bank, arm, 3, 143)
            self.assertEqual(image.size,(768,768))
            self.assertAlmostEqual(t[0][4],expected)
            self.assertEqual(len(t),7 if arm=='C' else 1)
        self.assertEqual({r[1] for r in t[1:]},set(range(6)))
        for slot, k, x, y, w, h in t[1:]:
            self.assertTrue(0 < x-w/2 < x+w/2 < 1 and 0 < y-h/2 < y+h/2 < 1)
            self.assertTrue(y+h/2 <= .375 or y-h/2 >= .625)

    def test_summary(self):
        root = ROOT / 'docs/development/package'
        det, cls = compute(root)
        self.assertEqual((len(det),len(cls)),(46,17))
        self.assertEqual([r['rare_hit'] for r in det
                          if r['view']=='prior' and r['panel']=='new'],[4,1,0,0])
        rows = list(records(root,'cells'))
        with self.assertRaises(ValueError):
            list(aggregate(rows+rows[:1]))


if __name__ == '__main__':
    unittest.main()
