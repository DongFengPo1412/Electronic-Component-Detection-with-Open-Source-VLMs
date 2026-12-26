"""Recompute the terminal candidate and automatic decisions using per-image counts."""
import csv
from pathlib import Path

from pcb_recovery import ARMS

GROUPS = {"fresh5": (5,80,14), "seen3": (3,17,2), "seen6": (6,79,17),
          "seen4": (5,74,11), "dslr": (6,583,44)}
COLUMNS = ("gt","rare_gt","pred","tp","fp","rare_tp","rare_fp","geo","rare_geo","sae",
           "added","extra_rare","extra_common","invalid","extra_correct","duplicate","connector_fp")


def summarize(rows):
    out, by = {}, {}
    for r in rows:
        panel,image,arm = [r[k] for k in ("panel","image","arm")]
        key = panel,image,arm
        if key in by or panel not in GROUPS or arm not in ARMS:
            raise ValueError("identity mismatch")
        n = {col:int(r[col]) for col in COLUMNS}
        if (min(n.values())<0 or n["tp"]+n["fp"]!=n["pred"] or n["tp"]>n["gt"]
                or n["geo"]>min(n["gt"],n["pred"]) or n["rare_geo"]>n["rare_gt"]
                or n["rare_tp"]>min(n["rare_gt"],n["tp"]) or n["rare_fp"]>n["fp"]
                or n["added"]!=n["extra_rare"]+n["extra_common"]+n["invalid"]
                or n["added"]>3 or n["extra_correct"]>n["added"]):
            raise ValueError("invalid counts")
        by[key]=n
        target=out.setdefault((panel,arm),dict(panel=panel,arm=arm,images=0,**dict.fromkeys(COLUMNS,0)))
        target["images"]+=1
        for k in COLUMNS:
            target[k]+=n[k]
    auto,queue = [],[]
    for panel, expected in GROUPS.items():
        for arm in ARMS:
            row=out[panel,arm]
            if tuple(row[k] for k in ("images","gt","rare_gt"))!=expected:
                raise ValueError("bad coverage")
            row["f1"]=round(200*row["tp"]/(row["gt"]+row["pred"]),5)
            if arm=="auto" and row["sae"]>out[panel,"P1"]["sae"]:
                auto.append(panel+" count error")
    for (p,i,m),d in by.items():
        b=by[p,i,"P1"]
        if any(d[k]!=b[k] for k in ("gt","rare_gt")):
            raise ValueError("GT changed")
        if m in ARMS[4:] and (d["pred"]-b["pred"]!=d["added"] or
                d["geo"]-b["geo"]!=d["added"]-d["invalid"] or
                d["rare_geo"]-b["rare_geo"]!=d["extra_rare"] or
                d["tp"]-b["tp"]!=d["extra_correct"]):
            raise ValueError("original matching lost")
        if m=="auto" and (d["fp"]>b["fp"] or d["rare_fp"]>b["rare_fp"] or
                          d["tp"]<b["tp"] or d["rare_tp"]<b["rare_tp"]):
            auto.append(p+"/"+i)
        if m=="queue" and d["invalid"]>1:
            queue.append(p+"/"+i)
    for arm,metric,flags in [("auto","rare_tp",auto),("queue","rare_geo",queue)]:
        origins=set()
        for (p,i,m),r in by.items():
            if p=="fresh5" and m==arm and r[metric]>by[p,i,"P1"][metric]:
                origins.add(i if i in {"wm","spi"} else "Adafruit")
        if len(origins)<2:
            flags.append("fewer than two fresh origins")
    if out["dslr","auto"]["rare_tp"]<=out["dslr","P1"]["rare_tp"]:
        auto.append("no DSLR gain")
    q=out["fresh5","queue"]
    if q["extra_rare"]<=out["fresh5","weak"]["extra_rare"] or any(
            q["extra_rare"]<out["fresh5",arm]["extra_rare"] for arm in ("pair","single")):
        queue.append("control")
    if q["invalid"]>q["extra_rare"]:
        queue.append("fresh burden")
    return list(out.values()),auto,queue


if __name__=="__main__":
    folder=Path(__file__).resolve().parents[1]/"docs/development/recovery"
    def read(k):
        with (folder/(k+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    rows,auto,queue=summarize(read("images"))
    if [{k:str(v) for k,v in row.items()} for row in rows]!=read("summary"):
        raise ValueError("summary mismatch")
    for name,reasons in (("auto",auto),("queue",queue)):
        print(name,"REJECT" if reasons else "eligible",reasons)
