"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R92)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R91_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213\master_tables_r68_r91.json")
R91_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213\PHASE1_THESIS_EVIDENCE_R68_R91.md")
R92_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round92-20261213\phase1_round92_score_report.json")
R92_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round92-20261213")


def _table_c_entry(sc_all: Dict[str, Any], ece_val: float) -> Dict[str, Any]:
    d6 = sc_all["6board_dslr_dev_6fam_583gt"]
    return {"micro": d6["micro_iou50"], "macro_f1": d6["macro_f1"], "ap": d6["coco_ap"], "per_class": d6["per_class"], "ece": ece_val}


def _table_c_row(label: str, d6: Dict[str, Any], ece_val: float) -> str:
    pc = d6["per_class"]
    m = d6["micro_iou50"]
    ap = d6["coco_ap"]
    w = f"ind:{pc['inductor']['tp']}/18, dio:{pc['diode']['tp']}/20, tra:{pc['transistor']['tp']}/6"
    return (
        f"| **{label}** | `583 GT` | **{m['tp']}/583** | {m['fp']} | **{m['f1']:.4f}** | "
        f"**{d6['macro_f1']:.4f}** | {ap['micro_AP50']:.4f} | {ap['macro_mAP50_95']:.4f} | {ece_val:.4f} | {w} |"
    )


def main() -> None:
    master = json.loads(R91_MASTER_JSON.read_text(encoding="utf-8"))
    r92 = json.loads(R92_REPORT.read_text(encoding="utf-8"))
    assert r92.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r92_v1"
    master["sources_sha256"]["r92"] = {"path": str(R92_REPORT), "sha256": file_sha256(R92_REPORT)}

    new_tc = {}
    for aid, lbl in (
        ("qwen3_r92_v6_3seed_plus_v7_16v", "qwen3_r92_v6_3seed_plus_v7_16v_6fam"),
        ("qwen3_r92_v6s101_v7_dualscale_8v", "qwen3_r92_v6s101_v7_dualscale_8v_6fam"),
        ("qwen3_r92_v7_rot4", "qwen3_r92_v7_rot4_6fam"),
    ):
        new_tc[lbl] = _table_c_entry(r92["arms"][aid], r92["ece_10bin"][aid]["ece_10bin"])
    new_tc.update(master["table_c_best_pure_vlm"])
    master["table_c_best_pure_vlm"] = new_tc

    master["round92_additions"] = {
        "factorial_2x2": r92["factorial_2x2"],
        "dualscale_arms": {aid: _table_c_entry(r92["arms"][aid], r92["ece_10bin"][aid]["ece_10bin"]) for aid in r92["arms"]},
        "paired_family_bootstrap_10k": r92["paired_family_bootstrap_10k"],
    }
    (R92_ARTIFACTS / "master_tables_r68_r92.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R91_MASTER_MD.read_text(encoding="utf-8").replace("R68–R91", "R68–R92")
    anchor = "| **Qwen3 R88 (`Crop7-v6 s101 Rot4 4-view`)** |"
    rows_md = "\n".join([
        _table_c_row("Qwen3 R92 (`Crop7-v6 3-seed + Crop7-v7 16-view`)", r92["arms"]["qwen3_r92_v6_3seed_plus_v7_16v"]["6board_dslr_dev_6fam_583gt"], r92["ece_10bin"]["qwen3_r92_v6_3seed_plus_v7_16v"]["ece_10bin"]),
        _table_c_row("Qwen3 R92 (`Crop7-v6 s101 + Crop7-v7 Dual-Scale 8-view`)", r92["arms"]["qwen3_r92_v6s101_v7_dualscale_8v"]["6board_dslr_dev_6fam_583gt"], r92["ece_10bin"]["qwen3_r92_v6s101_v7_dualscale_8v"]["ece_10bin"]),
        _table_c_row("Qwen3 R92 (`Crop7-v7 504px Hard-Mined Rot4`)", r92["arms"]["qwen3_r92_v7_rot4"]["6board_dslr_dev_6fam_583gt"], r92["ece_10bin"]["qwen3_r92_v7_rot4"]["ece_10bin"]),
    ])
    assert anchor in md_text
    md_text = md_text.replace(anchor, rows_md + "\n" + anchor, 1)

    f = r92["factorial_2x2"]
    bt_v7 = r92["paired_family_bootstrap_10k"]["r92_v7_rot4_vs_r84_v5_rot4"]
    bt_16 = r92["paired_family_bootstrap_10k"]["r92_v6_3seed_v7_16v_vs_r90_v6_3seed_old_v5_16v"]
    d8 = r92["arms"]["qwen3_r92_v6s101_v7_dualscale_8v"]["6board_dslr_dev_6fam_583gt"]
    d16 = r92["arms"]["qwen3_r92_v6_3seed_plus_v7_16v"]["6board_dslr_dev_6fam_583gt"]
    extra_md = [
        "",
        "## 表 O（Round 92 新增）：2×2 尺度 × 困难负样本析因对照与洁净双尺度集成 (`Crop7-v7`)",
        "",
        f"- **504px 无遮挡红框尺度迁移 (`R84 v5` -> `R92 v7`)**: `Micro-F1 = {f['504px_synthetic_r84_v5']['micro_f1']:.4f} -> {f['504px_hardmined_r92_v7']['micro_f1']:.4f}` (`Δ={bt_v7['pooled_delta_micro_f1']:+.4f}`, `win/tie/loss={bt_v7['win_tie_loss']}`, 95% CI=`{bt_v7['bootstrap_10000_ci95']}`, `excl0={bt_v7['bootstrap_excludes_zero']}`), `Macro-F1={f['504px_synthetic_r84_v5']['macro_f1']:.4f} -> {f['504px_hardmined_r92_v7']['macro_f1']:.4f}`, `Pure-BG FP={f['504px_synthetic_r84_v5']['pure_bg_fp']} -> {f['504px_hardmined_r92_v7']['pure_bg_fp']}`, `ECE={f['504px_synthetic_r84_v5']['ece']:.4f} -> {f['504px_hardmined_r92_v7']['ece']:.4f}`。",
        f"- **2×2 析因总结 (`DSLR_DEV_6FAM`, 583 GT)**: 448px 合成 `{f['448px_synthetic_r84_v4_s101']['micro_f1']:.4f}` / 困难挖掘 `{f['448px_hardmined_r88_v6_s101']['micro_f1']:.4f}`；504px 合成 `{f['504px_synthetic_r84_v5']['micro_f1']:.4f}` / 困难挖掘 `{f['504px_hardmined_r92_v7']['micro_f1']:.4f}`。",
        f"- **洁净双尺度硬挖掘集成**: `v6_s101 + v7 (8-view)` `Micro-F1={d8['micro_iou50']['f1']:.4f}` (`Macro={d8['macro_f1']:.4f}`); `v6_3seed + v7 (16-view)` **`Micro-F1={d16['micro_iou50']['f1']:.4f}` (`Macro={d16['macro_f1']:.4f}`)**, 相对 R90 污染版 `16-view` (`0.7910`) `Δ={bt_16['pooled_delta_micro_f1']:+.4f}` (`95% CI={bt_16['bootstrap_10000_ci95']}`).",
    ]
    (R92_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R92.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R92_OK")


if __name__ == "__main__":
    main()
