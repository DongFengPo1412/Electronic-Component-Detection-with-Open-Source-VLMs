"""Recompute the registered decision from per-image, per-class counts."""
import csv
from pathlib import Path

ARMS = [m+str(i) for i in (426, 427) for m in "BRST"]
RARE = {"inductor", "diode", "transistor"}
COUNTS = "gt pred hit geo small small_hit small_geo DR RD QU UQ".split()
LABELS = "capacitor resistor inductor diode transistor ic".split()


def summarize(cells):
    pools = {}
    seen = set()
    for c in cells:
        panel, view, arm, image, label = (c[k] for k in ("panel", "view", "arm", "image", "label"))
        token = panel, view, arm, image, label
        if token in seen or label not in LABELS:
            raise ValueError(token)
        seen.add(token)
        data = {k: int(c[k]) for k in COUNTS}
        if min(data.values()) < 0 or max(data["geo"], data["hit"], data["small"]) > data["gt"]:
            raise ValueError(token)
        if data["hit"] > data["pred"] or data["small_hit"] > min(data["small"], data["hit"]):
            raise ValueError(token)
        if data["small_geo"] > min(data["small"], data["geo"]):
            raise ValueError(token)
        if sum(data[k] for k in ("DR", "RD", "QU", "UQ")) > data["geo"]:
            raise ValueError(token)
        row = pools.setdefault((panel, view, arm), dict(panel=panel, view=view, arm=arm))
        for k, v in data.items():
            row[k] = row.get(k, 0) + v
        row["sae"] = row.get("sae", 0) + abs(data["gt"] - data["pred"])
        for name, labels in (("rare", RARE), ("L", {"inductor"})):
            for field in ("gt", "hit", "geo","pred"):
                key = name + "_" + field
                row[key] = row.get(key, 0) + (data[field] if label in labels else 0)
    for r in pools.values():
        r["fp"] = r["pred"] - r["hit"]
        r["fn"] = r["gt"] - r["hit"]
        r["f1"] = 200 * r["hit"] / (r["gt"] + r["pred"])
    return pools


def decide(cells):
    pools = summarize(cells)
    for p, v, n, total in [("probe", "zoom", 6, 79), ("dslr", "native", 6, 583)]:
        ref = None
        for m in ARMS:
            info = {(c["image"], c["label"]): (int(c["gt"]), int(c["small"])) for c in cells
                    if c["panel"] == p and c["view"] == v and c["arm"] == m}
            if len(info) != n*6 or len({i for i, _ in info}) != n or pools[p,v,m]["gt"] != total:
                raise ValueError("Incomplete panel")
            if ref is not None and ref != info:
                raise ValueError("Nonidentical targets")
            ref = info
    issues = []
    for seed in ("426", "427"):
        new = pools["probe","zoom","T"+seed]
        for m in "BRS":
            old = pools["probe","zoom",m+seed]
            failed = [k for k in ("rare_hit", "f1") if new[k] <= old[k]]
            failed += [k for k in ("fp", "sae") if new[k] > old[k]]
            failed += [k for k in ("small_hit", "L_hit", "rare_geo") if new[k] < old[k]]
            for a, b in (("DR", "RD"), ("QU", "UQ")):
                if new[a]+new[b] > old[a]+old[b]:
                    failed.append(a+"+"+b)
            if failed:
                issues.append((seed, m, ",".join(failed)))
        delta = {}
        for r in cells:
            if r["panel"] == "probe" and r["view"] == "zoom" and r["label"] in RARE:
                sign = {"B"+seed:-1, "T"+seed:1}.get(r["arm"], 0)
                delta[r["image"]] = delta.get(r["image"], 0) + sign * int(r["hit"])
        if sum(v > 0 for v in delta.values()) < 2:
            issues.append((seed, "B", "rare gains on fewer than two boards"))
        if pools["dslr","native","T"+seed]["f1"] < pools["dslr","native","B"+seed]["f1"] - .5:
            issues.append((seed, "B", "DSLR regression"))
    return issues


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "docs/development/paired"
    with (folder / "paired_cells.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = summarize(rows)
    with (folder / "paired_summary.csv").open(encoding="utf-8-sig") as f:
        expected = list(csv.DictReader(f))
    if [{k:str(v) for k,v in row.items()} for row in out.values()] != expected:
        raise ValueError("summary mismatch")
    issues = decide(rows)
    print("REJECT" if issues else "PASS", issues)
