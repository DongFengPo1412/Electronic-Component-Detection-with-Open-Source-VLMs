"""Recompute guarded classification results and per-photo regression checks."""
from pathlib import Path
import csv

LABELS = set("capacitor resistor inductor diode transistor ic".split())
RARE = set("diode inductor transistor".split())
ORDER = {"new3": (3,17), "seen6": (6,79), "seen4": (5,74), "dslr": (6,583)}


def summarize(cells):
    seen, images, panels = set(), {}, {}
    for c in cells:
        panel, arm, image, label = (c[k] for k in ["panel","arm","image","label"])
        key = panel, arm, image
        ident = key + (label,)
        if ident in seen or label not in LABELS:
            raise ValueError("duplicate or invalid cell")
        seen.add(ident)
        g,p,h,o,d = [int(c[k]) for k in ("gt","pred","hit","geo","dup")]
        if min(g,p,h,o,d) < 0 or h>min(g,p) or o>g or d>p-h:
            raise ValueError("invalid cell")
        for group, token, init in [(images,key,dict(panel=panel,arm=arm,image=image)),
                                   (panels,key[:2],dict(panel=panel,arm=arm))]:
            row = group.setdefault(token,init)
            for k,v in dict(gt=g,pred=p,hit=h,fp=p-h,fn=g-h,sae=abs(g-p),geo=o,dup=d).items():
                row[k] = row.get(k,0) + v
                if k in ("gt","pred","hit","fp","geo"):
                    col = "rare_"+k
                    row[col] = row.get(col,0) + (v if label in RARE else 0)
            row["L_hit"] = row.get("L_hit",0) + (h if label=="inductor" else 0)
    for key, r in images.items():
        if any(key+(k,) not in seen for k in LABELS) or r["geo"]>r["pred"]:
            raise ValueError("incomplete image or invalid total")
    for key,r in panels.items():
        r["rare_images"] = sum(v["rare_hit"]>0 for k,v in images.items() if k[:2]==key)
        r["f1"] = round(200*r["hit"]/max(1,r["pred"]+r["gt"]),5)
    return images,panels


def decision(cells, folds):
    images,panels = summarize(cells)
    fail = []
    cv = {r["arm"]:r for r in folds if r["fold"]=="ALL"}
    def value(arm,k):
        return int(cv[arm][k])
    if value("H","rare_hit")<=value("U","rare_hit") or value("H","rare_hit")<value("N","rare_hit"):
        fail.append("fold rare")
    if value("H","connector_to_rare")>=value("U","connector_to_rare") or value("H","common_to_rare")>value("U","common_to_rare"):
        fail.append("fold false alarms")
    for panel,(n,total) in ORDER.items():
        arms = ["P1","RT","U","N","H"] + ([] if panel=="new3" else ["B426","B427"])
        ref = None
        for arm in arms:
            gt = {(r["image"],r["label"]):int(r["gt"]) for r in cells if (r["panel"],r["arm"])==(panel,arm)}
            if len(gt)!=n*6 or sum(gt.values())!=total or (ref is not None and gt!=ref):
                raise ValueError("panel coverage")
            ref = gt
        b,h = panels[panel,"P1"],panels[panel,"H"]
        if h["hit"] < b["hit"] or h["sae"] > b["sae"]:
            fail.append(panel+" aggregate")
        improved = 0
        for name in sorted(set(k[0] for k in ref)):
            a,r = images[panel,"P1",name],images[panel,"H",name]
            if any(r[k]>a[k] for k in ("fp","rare_fp")) or r["rare_hit"]<a["rare_hit"]:
                fail.append(panel+"/"+name)
            improved += r["rare_hit"]>a["rare_hit"]
        if panel in ("new3","dslr"):
            if improved < (2 if panel=="new3" else 1) or h["rare_hit"] <= b["rare_hit"]:
                fail.append(panel+" no replicated gain")
            if h["rare_hit"] < max(panels[panel,m]["rare_hit"] for m in ("N","U")):
                fail.append(panel+" controls")
    return fail


if __name__ == "__main__":
    folder=Path(__file__).resolve().parents[1]/"docs/development/guard"
    def read(name):
        with (folder/(name+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    cells = read("guard_cells")
    for group,filename in zip(summarize(cells),("guard_images","guard_summary")):
        if [{k:str(v) for k,v in r.items()} for r in group.values()] != read(filename):
            raise ValueError(filename)
    failures = decision(cells,read("folds"))
    print("REJECT" if failures else "eligible for further evaluation",failures)
