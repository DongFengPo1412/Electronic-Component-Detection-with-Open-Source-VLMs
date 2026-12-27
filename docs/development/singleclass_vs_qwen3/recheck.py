"""Standard-library-only offline consistency check for public singleclass_vs_qwen3 summary tables."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"


def load_csv(name: str):
    with (TABLES / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    dec = json.loads((HERE / "decision.json").read_text(encoding="utf-8"))
    loc = load_csv("loc_3seed.csv")
    dslr = load_csv("stage2_totals_dslr.csv")
    reg5 = load_csv("stage2_totals_reg5.csv")
    misdel = load_csv("misdeletion_audit.csv")
    timing = load_csv("timing_pareto.csv")

    assert len(loc) == 6, f"Expected 6 rows in loc_3seed.csv, got {len(loc)}"
    assert len(dslr) == 20, f"Expected 20 rows in stage2_totals_dslr.csv, got {len(dslr)}"
    assert len(reg5) == 20, f"Expected 20 rows in stage2_totals_reg5.csv, got {len(reg5)}"
    assert len(misdel) == 16, f"Expected 16 rows in misdeletion_audit.csv, got {len(misdel)}"
    assert dec["dual_scorer_discrepancies"] == 0

    r6 = [float(r["loc_recall50"]) for r in loc if r["mode"] == "6cls"]
    r1 = [float(r["loc_recall50"]) for r in loc if r["mode"] == "1cls"]
    d_loc = (statistics.mean(r1) - statistics.mean(r6)) * 100.0
    assert abs(d_loc - float(dec["part1_localization"]["d_loc_recall_pp"])) < 1e-2

    for row in dslr + reg5:
        tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        assert abs(f1 - float(row["f1"])) < 1e-4, f"F1 mismatch on {row['arm']}"

    by_dslr = {r["arm"]: r for r in dslr}
    ref_f1 = float(by_dslr["YOLO6_Qwen3_1v_SoftTrust075"]["f1"]) * 100.0
    y1_f1 = float(by_dslr["YOLO1_Qwen3_8v_bg"]["f1"]) * 100.0
    y6_8v_st = float(by_dslr["YOLO6_Qwen3_8v_SoftTrust075"]["f1"]) * 100.0
    rn_rot4 = float(by_dslr["YOLO6_LightCNN_rot4_bg"]["f1"]) * 100.0
    assert abs((y1_f1 - ref_f1) - float(dec["part2_end_to_end"]["d_micro_f1_pp"])) < 1e-2

    unmixed_q3 = [r for r in timing if r["stage"] == "Qwen3_r88_6cls_dslr_orig1"]
    assert len(unmixed_q3) == 1 and "mixed_rot_batches=0" in unmixed_q3[0]["notes"]

    print(
        f"RECHECK_OK loc_6cls={statistics.mean(r6)*100:.2f}% loc_1cls={statistics.mean(r1)*100:.2f}% "
        f"d_loc={d_loc:+.4f}pp ref_softtrust1v={ref_f1:.2f}% y1_q3_8v={y1_f1:.2f}% "
        f"y6_q3_8v_st={y6_8v_st:.2f}% y6_rn18_rot4={rn_rot4:.2f}% "
        f"p1={dec['part1_localization']['verdict']} p2={dec['part2_end_to_end']['verdict']}"
    )


if __name__ == "__main__":
    main()
