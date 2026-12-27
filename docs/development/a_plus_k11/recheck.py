"""Offline stdlib-only verification of public docs/development/a_plus_k11/ tables & verdict."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"


def load_csv(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def f1_pct(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return (200.0 * tp / d) if d > 0 else 0.0


def main() -> None:
    totals = {r["arm"]: r for r in load_csv("totals.csv")}
    by_board = load_csv("by_board.csv")
    by_class = load_csv("by_class.csv")
    by_family = {r["family"]: r for r in load_csv("by_family.csv")}
    count36 = load_csv("count36.csv")
    decision = json.loads((HERE / "decision.json").read_text(encoding="utf-8"))

    # 1. Verify totals arithmetic
    for arm, r in totals.items():
        gt, pred = int(r["gt"]), int(r["pred"])
        tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
        assert gt == 583, f"{arm}: gt={gt}"
        assert tp + fp == pred and tp + fn == gt, f"{arm}: count mismatch"
        assert abs(f1_pct(tp, fp, fn) - float(r["f1_pct"])) < 1e-3, f"{arm}: f1 mismatch"
        p = (100.0 * tp / pred) if pred > 0 else 0.0
        rec = 100.0 * tp / gt
        assert abs(p - float(r["precision_pct"])) < 1e-3, f"{arm}: precision mismatch"
        assert abs(rec - float(r["recall_pct"])) < 1e-3, f"{arm}: recall mismatch"

    # 2. Verify by_board sums match totals
    brd_sum: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in by_board:
        s = brd_sum[r["arm"]]
        s[0] += int(r["tp"]); s[1] += int(r["fp"]); s[2] += int(r["fn"])
        s[3] += int(r["sae"]); s[4] += int(r["tp75"])
    for arm, s in brd_sum.items():
        r = totals[arm]
        assert s == [int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["sae"]), int(r["tp75"])], f"by_board mismatch: {arm}"

    # 3. Verify by_class sums & Macro6
    cls_sum: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    cls_cnt: dict[str, int] = defaultdict(int)
    for r in by_class:
        a = r["arm"]
        tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
        cls_sum[a][0] += tp; cls_sum[a][1] += fp; cls_sum[a][2] += fn
        cf1 = f1_pct(tp, fp, fn)
        assert abs(cf1 - float(r["f1_pct"])) < 1e-3, f"{a}/{r['label']} f1 mismatch"
        cls_sum[a][3] += cf1
        cls_cnt[a] += 1
    for arm, s in cls_sum.items():
        assert cls_cnt[arm] == 6
        r = totals[arm]
        assert (int(s[0]), int(s[1]), int(s[2])) == (int(r["tp"]), int(r["fp"]), int(r["fn"]))
        assert abs(s[3] / 6.0 - float(r["macro6_pct"])) < 1e-3, f"{arm}: macro6 mismatch"

    # 4. Verify count36 sums match SAE / MAE / exact_pos_29
    c36_sae: dict[str, int] = defaultdict(int)
    c36_ex: dict[str, int] = defaultdict(int)
    for r in count36:
        c36_sae[r["arm"]] += abs(int(r["pred"]) - int(r["gt"]))
        c36_ex[r["arm"]] += int(int(r["gt"]) > 0 and int(r["pred"]) == int(r["gt"]))
    for arm, sae in c36_sae.items():
        r = totals[arm]
        assert sae == int(r["sae"]) and abs(sae / 36.0 - float(r["mae"])) < 1e-4
        assert c36_ex[arm] == int(r["exact_pos_29"])

    # 5. Verify family & LOFO & decision verdict
    sa, sg = totals["A_K11"], totals["G_K11"]
    d_f1 = float(sa["f1_pct"]) - float(sg["f1_pct"])
    d_mac = float(sa["macro6_pct"]) - float(sg["macro6_pct"])
    assert abs(d_f1 - float(decision["primary_comparison"]["delta_f1_pp"])) < 1e-3
    assert abs(d_mac - float(decision["primary_comparison"]["delta_macro6_pp"])) < 1e-3
    fams_up = sum(1 for r in by_family.values() if float(r["delta_f1_pp"]) > 0.0)
    min_lofo = min(float(r["delta_lofo_pp"]) for r in by_family.values())
    assert fams_up == 2 and min_lofo < 0.0
    assert decision["verdict"] == "REJECT_KEEP_OLD_K11"
    assert decision["default_model_changed"] is False
    print(
        f"RECHECK_OK arms={len(totals)} G_K11={sg['f1_pct']}% A_K11={sa['f1_pct']}% "
        f"delta={d_f1:+.4f}pp fams_up={fams_up}/4 min_lofo={min_lofo:+.4f}pp verdict={decision['verdict']}"
    )


if __name__ == "__main__":
    main()
