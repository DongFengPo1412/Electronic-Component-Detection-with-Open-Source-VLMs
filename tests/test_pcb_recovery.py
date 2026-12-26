import csv
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from pcb_recovery import ARMS, RARE, recover, run
from pcb_recovery_audit import summarize


def rows(k):
    with (ROOT/"docs/development/recovery"/(k+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def box(x=0, label="diode", score=.7):
    return dict(label=label,score=score,box=[x,0,x+9,9])


def empty():
    return {k:[] for k in ARMS[:4]}


class Recovery(unittest.TestCase):
    def test_abstention_and_ties(self):
        raw=empty()
        raw.update(B426=[box(),box()],B427=[box(3)])
        self.assertEqual(len(recover(raw,"pair")),1)
        self.assertFalse(recover(raw,"auto"))
        raw["RT"]=[box(0,"ic")]
        self.assertFalse(recover(raw,"auto"))
        raw["RT"]=[box(0,"diode",.25)]
        self.assertEqual(len(recover(raw,"auto")),1)
        raw["P1"]=[box(0,"ic",.25)]
        self.assertFalse(recover(raw,"auto"))

    def test_no_mutation_or_new_base(self):
        raw=empty()
        raw.update(P1=[box(-20),box(0,score=.1)], B426=[box()],B427=[box()])
        before=deepcopy(raw)
        outputs=run(raw)
        self.assertEqual(raw,before)
        self.assertEqual(outputs["P1"],[box(-20)])
        self.assertEqual(len(outputs["auto"]),2)
        self.assertEqual(outputs["auto"][0],box(-20))
        raw["B427"][0]["label"]="inductor"
        self.assertEqual(len(run(raw)["auto"]),1)

    def test_review_cap(self):
        raw=empty()
        for k in ("B426","B427"):
            raw[k]=[box(x*20) for x in range(7)]
        self.assertEqual(len(recover(raw,"queue")),3)
        raw["B426"][1]["score"]=float("nan")
        with self.assertRaises(ValueError):
            recover(raw,"queue")

    def test_predeclared_gates(self):
        images=rows("images")
        summary,auto,queue=summarize(images)
        self.assertEqual([{k:str(v) for k,v in r.items()}for r in summary],rows("summary"))
        self.assertIn("fewer than two fresh origins",auto)
        self.assertIn("no DSLR gain",auto)
        self.assertIn("control",queue)
        self.assertIn("fresh5/lipo",queue)
        self.assertIn("fresh burden",queue)
        self.assertEqual(sum(int(r["added"]) for r in images if r["arm"]=="auto"),0)
        with self.assertRaises(ValueError):
            summarize(images+[images[0]])
        with self.assertRaises(ValueError):
            summarize(images[1:])

    def test_all_image_totals(self):
        cells,targets,candidates=defaultdict(list),defaultdict(list),defaultdict(list)
        def key(r):
            return r["panel"],r["image"],r["arm"]
        for name,index in [("cells",cells),("matches",targets),("suggestions",candidates)]:
            for r in rows(name):
                index[key(r)].append(r)
        for r in rows("images"):
            g=key(r)
            self.assertEqual(len(cells[g]),6)
            self.assertEqual(len(targets[g]),int(r["gt"]))
            self.assertEqual(len(candidates[g]),int(r["added"]))
            for f in ("gt","pred","tp","geo"):
                self.assertEqual(sum(int(x[f]) for x in cells[g]),int(r[f]))
            self.assertEqual(sum(abs(int(x["gt"])-int(x["pred"])) for x in cells[g]),int(r["sae"]))
            self.assertEqual(sum(x["target"] in RARE for x in candidates[g]),int(r["extra_rare"]))
            self.assertEqual(sum(x["target"]=="none" for x in candidates[g]),int(r["invalid"]))
            self.assertEqual(sum(int(x["typed"]) for x in candidates[g]),int(r["extra_correct"]))
            for c,field in (("typed","tp"),("location","geo")):
                assigned=[x for x in targets[g] if int(x[c])>=0]
                self.assertEqual(len(assigned),len({x[c] for x in assigned}))
                self.assertEqual(len(assigned),int(r[field]))
                self.assertEqual(sum(x["label"] in RARE for x in assigned),int(r["rare_"+field]))

    def test_fresh_evidence(self):
        pool=rows("ceiling")
        self.assertEqual(len(pool),14)
        self.assertEqual(sum(int(r["any_position"]) for r in pool),9)
        self.assertEqual(sum(int(r["any_typed"]) for r in pool),4)
        self.assertLess(max(float(r["highest_typed_score"]) for r in pool),.25)
        self.assertEqual(Counter(r["mount"] for r in rows("parts")),{"SMD":70,"THT":10})
        self.assertEqual(len({(r["board"],r["ref"]) for r in rows("parts")}),80)
        self.assertEqual(len(rows("matches")),7497)


if __name__=="__main__":
    unittest.main()
