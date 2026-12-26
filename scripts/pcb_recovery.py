"""Budgeted recovery of missed PCB locations. Inputs are detector predictions only."""
from math import isfinite

RARE = frozenset(("diode", "inductor", "transistor"))
LABELS = RARE | {"resistor", "capacitor", "ic"}
ARMS = ("P1", "RT", "B426", "B427", "weak", "single", "pair", "queue", "auto")


def overlap(a, b):
    x, y, u, v = a
    l, t, r, d = b
    inter = max(0, min(u,r)-max(x,l)) * max(0, min(v,d)-max(y,t))
    return inter / ((u-x)*(v-y)+(r-l)*(d-t)-inter)


def nearest(q, rows):
    return max(((overlap(q["box"], r["box"]), -i) for i,r in enumerate(rows)),
               default=(0, 0))


def recover(raw, variant):
    """Return only supplemental boxes, in priority order. Never mutate the base."""
    if variant not in ARMS[4:]:
        raise ValueError("unknown recovery mode")
    for key in ARMS[:4]:
        for r in raw[key]:
            x,y,u,v = r["box"]
            if (not all(map(isfinite,(x,y,u,v))) or u<=x or v<=y or
                    not 0 <= r["score"] <= 1 or r["label"] not in LABELS):
                raise ValueError("invalid prediction")
    base = [q for q in raw["P1"] if q["score"]>=.25]
    weak = [q for q in raw["P1"] if .05<=q["score"]<.25]
    rt = [q for q in raw["RT"] if q["score"]>=.25]
    def novel(rows):
        return [q for q in rows if nearest(q,base)[0]<.5]
    a,b = [novel([q for q in raw[key] if q["score"]>=.25]) for key in ARMS[2:4]]
    ranked = []
    if variant in ("weak","single"):
        for q in (novel(weak) if variant=="weak" else a):
            ranked.append(((q["label"] in RARE,q["score"]),dict(q,source=variant)))
    else:
        for i,q in enumerate(a):
            sim, neg = nearest(q,b)
            if sim<.5 or nearest(b[-neg],a)[1]!=-i:
                continue
            other = b[-neg]
            # Equal-coordinate mean. Scores from different architectures are never averaged.
            box = [(x+y)/2 for x,y in zip(q["box"],other["box"])]
            score = min(q["score"],other["score"])
            same = q["label"]==other["label"]
            label = max((q,other),key=lambda u:u["score"])["label"]
            rare = same and label in RARE
            both = dict(box=box,score=score,label=label,source="pair",same=same)
            if nearest(both,base)[0]>=.5:
                continue
            def confirms(rows):
                return any(r["label"]==label and overlap(box,r["box"])>=.5 for r in rows)
            rt_ok, weak_ok = confirms(rt), confirms(weak)
            if variant=="auto" and not (rare and (rt_ok or weak_ok)):
                continue
            priority = (rare, same, score, sim)
            if variant!="pair":
                both.update(rt=rt_ok,weak=weak_ok)
                priority = (rare,rt_ok or weak_ok,same,score,sim)
            ranked.append((priority,both))
    out = []
    for _,q in sorted(ranked,key=lambda e:e[0],reverse=True):
        if nearest(q,out)[0]<.5:
            out.append(q)
            if len(out)==3:
                break
    return out


def run(raw):
    results = {k:[q for q in raw[k] if q["score"]>=.25] for k in ARMS[:4]}
    for variant in ARMS[4:]:
        results[variant] = results["P1"] + recover(raw,variant)
    return results
