"""Reconcile results used for the PCB study. Public count tables only, no inference."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "docs"
DEV = ROOT / "development"
RARE = {"diode", "transistor", "inductor"}
ALL = RARE | {"resistor", "capacitor", "ic"}


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, context):
    if not ok:
        raise ValueError(context)


def measure(rows):
    require(len(rows) == len({(r["board"], r["label"]) for r in rows}) == 36, "board-class cells")
    require(len({r["board"] for r in rows}) == 6 and {r["label"] for r in rows} == ALL, "scope")
    result = Counter()
    for r in rows:
        g, p, t, high = (int(r[k]) for k in ("gt", "pred", "tp", "tp75"))
        require(0 <= t <= min(g, p) and 0 <= high <= min(g, p), "invalid counts")
        result.update(gt=g, pred=p, tp=t, fp=p-t, fn=g-t, sae=abs(p-g), tp75=high)
        if r["label"] in RARE:
            result.update(rare_gt=g, rare_tp=t, rare_fp=p-t)
    result["f1"] = round(200 * result["tp"] / (result["gt"] + result["pred"]), 2)
    return dict(result)


def audit():
    ledger = read(DEV / "board_counts.csv")
    raw = read(ROOT / "phase1_rounds/round107-110/model_board_class.csv")
    raw = [r for r in raw if r["label"] != "ALL" and r["matched_cohort"] == "True"]
    lookup = {(r["model"] + "_A_" + r["mode"], r["side_id"], r["label"]): r for r in raw}
    require(len(raw) == len(lookup) == 216, "native key count")
    counts = {}
    for scope, methods, seeds in (
        ("native", [m + "_A_" + x for m in ("qwen3", "qwen2", "deepseek") for x in ("W", "T")], ("0",)),
        ("vlm_fixed_pool", ["G", "K10", "K01", "K11"], ("0",)),
        ("paired48", ["plain", "visual"], ("42", "102")),
    ):
        for m in methods:
            for seed in seeds:
                rr = [r for r in ledger if (r["scope"], r["method"], r["seed"]) == (scope, m, seed)]
                if scope == "native":
                    for r in rr:
                        other = lookup.pop((m, r["board"], r["label"]))
                        for a, b in (("pred", "pred"), ("gt", "gt"), ("tp", "tp"), ("tp75", "iou75_tp")):
                            require(r[a] == other[b], (m, r["board"], r["label"], a))
                name = m if seed == "0" else m + seed
                counts[name] = measure(rr)
                gt = (162, 16) if scope == "paired48" else (583, 44)
                require((counts[name]["gt"], counts[name]["rare_gt"]) == gt, name)
    require(not lookup, "unmatched native rows")
    counts["cpu"] = measure(read(DEV / "cpu_classes.csv"))
    expected = {
        # TP, FP, rare TP, rare FP, counting SAE, F1 percent
        "qwen3_A_T": (250, 2116, 3, 152, 1805, 16.95),
        "qwen2_A_T": (35, 593, 0, 308, 705, 5.78),
        "deepseek_A_T": (0, 1, 0, 0, 582, 0.0),
        "G": (345, 262, 0, 31, 190, 57.98),
        "K11": (449, 70, 20, 15, 120, 81.49),
        "cpu": (450, 88, 1, 16, 147, 80.29),
        "plain42": (62, 64, 4, 6, 70, 43.06),
        "visual42": (70, 52, 3, 4, 60, 49.30),
        "plain102": (55, 81, 4, 5, 82, 36.91),
        "visual102": (60, 82, 4, 5, 68, 39.47),
    }
    for name, want in expected.items():
        require(tuple(counts[name][k] for k in ("tp", "fp", "rare_tp", "rare_fp", "sae", "f1")) == want, name)
    cpu = read(DEV / "cpu_local.csv")
    require(len(cpu) == 6 and round(median(float(r["end_s"]) for r in cpu), 2) == 12.45, "CPU time")
    errors = [r for r in read(DEV / "recheck_errors.csv") if r["group_by"] == "label"]
    rare = [r for r in errors if r["name"] in RARE]
    require(len(rare) == 3, "rare classes")
    for key, want in (("after_TP", 20), ("after_no_overlap_050", 10), ("after_wrong_labels_only", 14)):
        require(sum(int(r[key]) for r in rare) == want, key)
    images = read(DEV / "recovery/images.csv")
    rec = [r for r in images if r["panel"] == "fresh5"]
    for arm, want in {"P1": (16, 67, 0, 0), "RT": (11, 2, 0, 0),
                      "B426": (20, 23, 3, 0), "B427": (28, 24, 2, 0),
                      "weak": (17, 79, 2, 1), "auto": (16, 67, 0, 0)}.items():
        sel = [r for r in rec if r["arm"] == arm]
        require(len(sel) == len({r["image"] for r in sel}) == 5, arm)
        require(tuple(sum(int(r[k]) for r in sel) for k in
                      ("gt", "rare_gt", "tp", "fp", "rare_geo", "rare_tp")) == (80, 14, *want), arm)
    auto = [r for r in images if r["arm"] == "auto"]
    require(len(auto) == 25 and all(int(r["added"]) == 0 for r in auto), "automatic additions")
    return counts


if __name__ == "__main__":
    for method, result in audit().items():
        print(method, result)
