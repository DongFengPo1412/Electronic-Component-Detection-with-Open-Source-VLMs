"""Attribution on locked records. No fitting, model selection or threshold sweep."""
from collections import Counter
from pathlib import Path
import csv
import math

RARE = {"diode", "inductor", "transistor"}


def reasons(r, arm):
    old, close, wide = r["label"], r[arm+"1"], r[arm+"2"]
    score, gap = float(r["score"]), float(r[arm+"_margin"])
    if not .25 <= score <= 1 or not math.isfinite(gap) or gap < 0:
        raise ValueError("bad score or gap")
    if close != wide:
        return old, "disagree"
    if old == close:
        return old, "already_same"
    if gap < .15:
        return old, "gap"
    if score >= .8:
        return old, "protected"
    if close == "connector":
        return "discard", "discard"
    if "capacitor" in (old, close) or not {old, close} & RARE:
        return old, "restricted"
    return close, "relabel"


def attribute(rows, links, items, edges):
    owner = {r["id"]: r["fold"] for r in items if r["arm"]=="H"}
    if len(owner)!=324 or len(set(owner.values()))!=6:
        raise ValueError("bad held groups")
    for r in edges:
        if r["fold"] not in set(owner.values()) | {"ALL"} or any(owner[k]==r["fold"] for k in (r["left"],r["right"])):
            raise ValueError("held edge endpoint")
    if len(set((r["fold"],r["left"],r["right"]) for r in edges))!=len(edges):
        raise ValueError("repeated edge")
    full = [r for r in edges if r["fold"]=="ALL"]
    print("edges, distinct endpoints:",len(full),len({r[k] for r in full for k in ("left","right")}))
    for a in "UNH":
        part = [r for r in items if r["arm"]==a]
        if len(part)!=324 or {r["id"]: r["fold"] for r in part}!=owner:
            raise ValueError("fold support mismatch")
        print(a,"correct crops", {k: sum(r["gt"]==r["label"]==k for r in part) for k in sorted(RARE|{"connector"})})
    pos = {(r["panel"],r["image"],r["index"]):r for r in rows}
    if len(rows)!=len(pos) or len(rows)!=666:
        raise ValueError("proposal identity")
    for a in "UNH":
        counts = Counter()
        for r in rows:
            label, reason = reasons(r,a)
            if label != r[a]:
                raise ValueError("action mismatch")
            counts[reason] += 1
        print(a,"gate",dict(counts))
    print("N to H changed first, second, either, final:",
          *(sum(r["N"+k]!=r["H"+k] for r in rows) for k in ("1","2")),
          sum(any(r["N"+k]!=r["H"+k] for k in ("1","2")) for r in rows),
          sum(r["N"]!=r["H"] for r in rows))
    output = []
    for panel in ("new3","seen6","seen4","dslr"):
        for k in sorted(RARE):
            part = [r for r in links if r["panel"]==panel and r["label"]==k and r["arm"]=="P1"]
            geo = [pos[panel,r["image"],r["geo"]] for r in part if int(r["geo"])>=0]
            out = dict(panel=panel,label=k,gt=len(part),located=len(geo),
                       original=sum(r["label"]==k for r in geo))
            for a in "UNH":
                out[a+"_both"] = sum(r[a+"1"]==r[a+"2"]==k for r in geo)
                out[a+"_final"] = sum(r[a]==k for r in geo)
            output.append(out)
    return output


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"docs/development/guard"
    def read(name):
        with (path/(name+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    output = attribute(*(read(k) for k in ("actions","links","fold_items","edges")))
    if [{k:str(v) for k,v in r.items()} for r in output]!=read("guard_diagnosis"):
        raise ValueError("diagnosis mismatch")
