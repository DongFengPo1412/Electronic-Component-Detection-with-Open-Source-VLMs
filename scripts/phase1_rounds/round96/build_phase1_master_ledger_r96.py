"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R96),
updating Table C & Table S with Qwen2-VL-2B Crop7-v7 Multi-Scale Hard-Mined results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R95_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round95-20261213\master_tables_r68_r95.json")
R95_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round95-20261213\PHASE1_THESIS_EVIDENCE_R68_R95.md")
R96_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213\phase1_round96_score_report.json")
R96_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213")


def _weak_str(sc: dict) -> str:
    pc = sc["per_class"]
    return f"ind:{pc['inductor']['tp']}/{pc['inductor']['gt']}, dio:{pc['diode']['tp']}/{pc['diode']['gt']}, tra:{pc['transistor']['tp']}/{pc['transistor']['gt']}"


def _table_c_row(label: str, d6: dict, ece_v: float) -> str:
    m = d6["micro_iou50"]
    ap = d6["coco_ap"]
    return (
        f"| **{label}** | `583 GT` | **{m['tp']}/583** | {m['fp']} | **{m['f1']:.4f}** | **{d6['macro_f1']:.4f}** | "
        f"{ap['micro_AP50']:.4f} | {ap['macro_mAP50_95']:.4f} | {ece_v:.4f} | {_weak_str(d6)} |"
    )


def main() -> None:
    master = json.loads(R95_MASTER_JSON.read_text(encoding="utf-8"))
    r96 = json.loads(R96_REPORT.read_text(encoding="utf-8"))
    assert r96.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r96_v1"
    master["sources_sha256"]["r96"] = {"path": str(R96_REPORT), "sha256": file_sha256(R96_REPORT)}
    master["round96_additions"] = {
        "qwen2_crop7v7_arms": r96["arms"],
        "ece_6family": r96["ece_6family"],
        "fp_breakdown_6family": r96["fp_breakdown_6family"],
        "threshold_sweep": r96["threshold_sweep"],
        "paired_family_bootstrap": r96["paired_family_bootstrap"],
    }
    (R96_ARTIFACTS / "master_tables_r68_r96.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R95_MASTER_MD.read_text(encoding="utf-8").replace("R68–R95", "R68–R96")
    anchor = "| **Qwen2 R95 (`Multi-Scale Union + Crop7-v4 Rot4`)** |"
    assert anchor in md_text, "Could not locate Qwen2 R95 Table C anchor line"

    u7 = r96["arms"]["qwen2_r96_union_v7_rot4"]["DSLR_DEV_6FAM_583gt"]
    u8 = r96["arms"]["qwen2_r96_union_v6v7_8v"]["DSLR_DEV_6FAM_583gt"]
    u12 = r96["arms"]["qwen2_r96_union_v4v6v7_12v"]["DSLR_DEV_6FAM_583gt"]
    ins_rows = [
        _table_c_row("Qwen2 R96 (`Multi-Scale Union + Crop7-v7 Rot4`)", u7, r96["ece_6family"]["qwen2_r96_union_v7_rot4"]),
        _table_c_row("Qwen2 R96 (`Multi-Scale Union + v6+v7 8-view`)", u8, r96["ece_6family"]["qwen2_r96_union_v6v7_8v"]),
    ]
    if u12["micro_iou50"]["f1"] > max(u7["micro_iou50"]["f1"], u8["micro_iou50"]["f1"]):
        ins_rows.insert(0, _table_c_row("Qwen2 R96 (`Multi-Scale Union + v4+v6+v7 12-view`)", u12, r96["ece_6family"]["qwen2_r96_union_v4v6v7_12v"]))
    md_text = md_text.replace(anchor, "\n".join(ins_rows) + "\n" + anchor, 1)

    r95_u6 = r96["refs_matched"]["r95_union_v6_rot4"]["DSLR_DEV_6FAM_583gt"]
    fp_r95 = r96["refs_fp_breakdown_6family"]["r95_union_v6_rot4"]
    fp_u7 = r96["fp_breakdown_6family"]["qwen2_r96_union_v7_rot4"]
    fp_u8 = r96["fp_breakdown_6family"]["qwen2_r96_union_v6v7_8v"]
    bu7 = r96["paired_family_bootstrap"]["union_v7_vs_r95_union_v6"]
    bu8 = r96["paired_family_bootstrap"]["union_v6v7_vs_r95_union_v6"]
    b_r85 = r96["paired_family_bootstrap"]["union_v6v7_vs_r85_t768_v4"]

    extra_md = [
        "",
        "## 表 S（Round 96 新增）：`Qwen2-VL-2B` 多尺度（`T768 + Sub-448`）真实 Stage-1 困难样本微调 `Crop7-v7`（`DSLR_DEV_6FAM`, 583 GT）",
        "",
        f"- **全 6 家族对比 (`583 GT`)**: `R95 Union+v6` `Micro-F1={r95_u6['micro_iou50']['f1']:.4f}` (`Macro={r95_u6['macro_f1']:.4f}`, `pure/low_iou/wrong={fp_r95['pure_bg_lt01']}/{fp_r95['low_iou_01_to_05']}/{fp_r95['wrong_cls_ge05']}`) -> **`Union+v7` `{u7['micro_iou50']['f1']:.4f}`** (`Macro={u7['macro_f1']:.4f}`, `5-fresh={r96['arms']['qwen2_r96_union_v7_rot4']['5fresh_472gt']['micro_iou50']['f1']:.4f}`, `FP={u7['micro_iou50']['fp']}`, `pure/low_iou/wrong={fp_u7['pure_bg_lt01']}/{fp_u7['low_iou_01_to_05']}/{fp_u7['wrong_cls_ge05']}`) -> **`Union+v6+v7 (8v)` `{u8['micro_iou50']['f1']:.4f}`** (`Macro={u8['macro_f1']:.4f}`, `ECE={r96['ece_6family']['qwen2_r96_union_v6v7_8v']:.4f}`, `pure/low_iou/wrong={fp_u8['pure_bg_lt01']}/{fp_u8['low_iou_01_to_05']}/{fp_u8['wrong_cls_ge05']}`) / **`v4+v6+v7 (12v)` `{u12['micro_iou50']['f1']:.4f}`**。",
        f"- **10,000 次家族配对 Bootstrap (`N=6`)**: `Union+v7` vs `R95 Union+v6` `Δ={bu7['pooled_delta_micro_f1']:+.4f}` (`win/tie/loss={bu7['win_tie_loss']}`, 95% CI=`{bu7['bootstrap_10000_ci95']}`, `excl0={bu7['bootstrap_excludes_zero']}`)；`Union+v6+v7` vs `R95 Union+v6` `Δ={bu8['pooled_delta_micro_f1']:+.4f}` (`win/tie/loss={bu8['win_tie_loss']}`, 95% CI=`{bu8['bootstrap_10000_ci95']}`)；vs `R85 T768+v4` `Δ={b_r85['pooled_delta_micro_f1']:+.4f}` (`95% CI={b_r85['bootstrap_10000_ci95']}`, `excl0={b_r85['bootstrap_excludes_zero']}`)。",
    ]
    (R96_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R96.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R96_OK")


if __name__ == "__main__":
    main()
