import contextlib
import csv
import io
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pcb_guard import LABELS, RARE, matrix, mine, fit, act
from pcb_guard_audit import decision, summarize
from pcb_guard_attribution import attribute


def read(name):
    with (ROOT / "docs/development/guard" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class TestGuard(unittest.TestCase):
    def test_weighted_pair_solution(self):
        rng = np.random.default_rng(94)
        x, y = rng.normal(size=(9,4)), rng.normal(size=(9,2))
        weights = rng.uniform(.5,1.4,9)
        pairs = [(1,2,.5),(1,3,.5)]
        xx, yy = [x*weights[:,None]**.5], [y*weights[:,None]**.5]
        for a,b,s in pairs:
            xx.append(s**.5 * (x[a:a+1]-x[b:b+1]))
            yy.append(s**.5 * (y[a:a+1]-y[b:b+1]))
        z, u = np.vstack(xx), np.vstack(yy)
        expected = np.linalg.solve(z.T@z + .25*np.eye(4),z.T@u)
        np.testing.assert_allclose(matrix(x,y,weights,pairs),expected,rtol=1e-10,atol=1e-10)

    def test_group_safety(self):
        rows = [dict(label=k,source=s) for k,s in
                [("diode","A"),("resistor","B"),("resistor","C"),("resistor","A")]]
        features = np.array([[1.,0.],[0.,1.],[1.,0.],[1.,0.]])
        self.assertEqual(mine(rows,features,{0,1,3}),[(0,1)])
        with self.assertRaises(ValueError):
            fit(None,rows,{0,1,3},[(0,2)],"H")

    def test_protection(self):
        def vote(k,g=.15):
            vector = np.zeros(7)
            vector[LABELS.index(k)] = g
            return vector
        def apply(a,b,score=.5,label="ic"):
            return act(label,score,np.array([a,b]))
        c, l = vote("connector"),vote("inductor")
        self.assertIsNone(apply(c,c))
        self.assertEqual(apply(c,c,.8),"ic")
        self.assertEqual(apply(l,l),"inductor")
        self.assertEqual(apply(l,vote("inductor",.1499)),"ic")
        self.assertEqual(apply(l,c),"ic")
        self.assertEqual(apply(l,l,label="capacitor"),"capacitor")
        with self.assertRaises(ValueError):
            apply(c,c,.249)

    def test_heldout_results(self):
        rows, folds = read("fold_items"), read("folds")
        self.assertEqual(len(folds),21)
        for r in folds:
            block = [t for t in rows if t["arm"]==r["arm"] and r["fold"] in {"ALL",t["fold"]}]
            self.assertTrue(block)
            self.assertEqual(len(block),int(r["n"]))
            for key, test in {
                "rare_hit": lambda x: x["gt"] in RARE and x["gt"]==x["label"],
                "common_to_rare": lambda x: x["gt"] not in RARE|{"connector"} and x["label"] in RARE,
                "connector_to_rare": lambda x: x["gt"]=="connector" and x["label"] in RARE,
                "reject": lambda x: x["gt"]==x["label"]=="connector"
            }.items():
                self.assertEqual(sum(map(test,block)),int(r[key]))
        edges = read("edges")
        with contextlib.redirect_stdout(io.StringIO()):
            out = attribute(read("actions"),read("links"),rows,edges)
            self.assertEqual([{k:str(v) for k,v in x.items()} for x in out],read("guard_diagnosis"))
            edges[0]["left"] = next(t["id"] for t in rows if t["fold"]==edges[0]["fold"])
            with self.assertRaises(ValueError):
                attribute(read("actions"),read("links"),rows,edges)

    def test_rejection_is_per_photo(self):
        cells = read("guard_cells")
        flags = decision(cells,read("folds"))
        self.assertEqual(set(flags),{"fold rare","new3 no replicated gain","new3 controls","dslr/s1_front"})
        with self.assertRaises(ValueError):
            summarize(cells + cells[:1])
        with self.assertRaises(ValueError):
            decision(cells[1:],read("folds"))
        self.assertEqual(sum(r["N"]!=r["H"] for r in read("actions")),0)

    def test_header_controls(self):
        for name,n,k in [("header_diagnostic",29,"discard"),("detached",115,"clear")]:
            h = [r for r in read(name) if r["arm"]=="H"]
            self.assertEqual(len(h),n)
            self.assertEqual(sum(int(r[k]) for r in h),0)

        ranks = read("view_ranks")
        old = [r for r in ranks if r["panel"]=="previous"]
        self.assertEqual(len({r["cluster"] for r in old}),19)
        self.assertEqual(len(ranks),144)
        self.assertFalse(any(r["near"]==r["wide"]=="connector" for r in ranks))


if __name__ == "__main__":
    unittest.main()
