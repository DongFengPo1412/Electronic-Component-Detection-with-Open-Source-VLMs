"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R91)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R90_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213\master_tables_r68_r90.json")
R90_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213\PHASE1_THESIS_EVIDENCE_R68_R90.md")
R91_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213\phase1_round91_score_report.json")
R91_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213")


def _table_c_entry(sc_all: Dict[str, Any], ece_val: float) -> Dict[str, Any]:
    d6 = sc_all["6board_dslr_dev_6fam_583gt"]
    return {
        "micro": d6["micro_iou50"],
        "macro_f1": d6["macro_f1"],
        "ap": d6["coco_ap"],
        "per_class": d6["per_class"],
        "ece": ece_val,
    }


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
    master = json.loads(R90_MASTER_JSON.read_text(encoding="utf-8"))
    r91 = json.loads(R91_REPORT.read_text(encoding="utf-8"))
    assert r91.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r91_v1"
    master["sources_sha256"]["r91"] = {"path": str(R91_REPORT), "sha256": file_sha256(R91_REPORT)}

    q2_v6 = r91["arms"]["qwen2_r91_v6_rot4"]
    q2_v6_ece = r91["ece_10bin"]["qwen2_r91_v6_rot4"]["ece_10bin"]
    master["table_c_best_pure_vlm"]["qwen2_r91_v6_rot4_6fam"] = _table_c_entry(q2_v6, q2_v6_ece)

    master["round91_additions"] = {
        "qwen2_crop7v6_arms": {aid: _table_c_entry(r91["arms"][aid], r91["ece_10bin"][aid]["ece_10bin"]) for aid in r91["arms"]},
        "paired_family_bootstrap_10k": r91["paired_family_bootstrap_10k"],
        "cross_model_transfer": r91["cross_model_transfer"],
    }
    (R91_ARTIFACTS / "master_tables_r68_r91.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = R90_MASTER_MD.read_text(encoding="utf-8").replace("R68–R90", "R68–R91")
    anchor = "| **Qwen2 R85 (`Crop7-v4 Rot4-TTA 4-view`)** |"
    q2_row = _table_c_row("Qwen2 R91 (`Crop7-v6 Rot4-TTA 4-view`)", q2_v6["6board_dslr_dev_6fam_583gt"], q2_v6_ece)
    assert anchor in md_text
    md_text = md_text.replace(anchor, q2_row + "\n" + anchor, 1)

    d6 = q2_v6["6board_dslr_dev_6fam_583gt"]
    bt = r91["paired_family_bootstrap_10k"]["qwen2_r91_v6_rot4_vs_r85_v4_rot4"]
    bl = r91["arms"]["qwen2_r91_v4_v6_blend"]["6board_dslr_dev_6fam_583gt"]
    tr = r91["cross_model_transfer"]
    q2_tr = tr["qwen2_v4_to_v6"]
    q3_tr = tr["qwen3_s101_v4_to_v6"]

    extra_md = [
        "",
        "## 表 N（Round 91 新增）：对称 `Qwen2-VL-2B` 真实 Stage-1 困难负样本微调 (`Crop7-v6`) 与跨模型机制迁移对照",
        "",
        f"- **Qwen2 R91 `Crop7-v6 Rot4` (`DSLR_DEV_6FAM`, 583 GT / 550 冻结候选)**: `TP={d6['micro_iou50']['tp']}/583`, `FP={d6['micro_iou50']['fp']}`, **`Micro-F1={d6['micro_iou50']['f1']:.4f}`**, `Macro-F1={d6['macro_f1']:.4f}`, `Micro-AP50={d6['coco_ap']['micro_AP50']:.4f}`, `ECE={q2_v6_ece:.4f}`；`v4+v6` 融合达到 `Micro-F1={bl['micro_iou50']['f1']:.4f}`。",
        f"- **10,000 次配对家族检验 (`R91 Qwen2 v6` vs `R85 Qwen2 v4`, `N=6`)**: `ΔMicro-F1 = {bt['pooled_delta_micro_f1']:+.4f}` (`win/tie/loss={bt['win_tie_loss']}`, 95% CI=`{bt['bootstrap_10000_ci95']}`, `excludes_zero={bt['bootstrap_excludes_zero']}`)。",
        f"- **误报结构拆解 (`pure_bg` / `low_iou_01_to_05`)**: `pure_bg` `{q2_tr['v4_pure_bg_fp']} -> {q2_tr['v6_pure_bg_fp']}`，原生主要瓶颈 `low_iou_01_to_05` `{q2_tr['v4_low_iou_fp']} -> {q2_tr['v6_low_iou_fp']}`。",
        f"- **跨模型机制迁移对照 (`v4 -> v6`)**: Qwen3 (`{q3_tr['v4_f1']:.4f} -> {q3_tr['v6_f1']:.4f}`, `Δ={q3_tr['delta_f1']:+.4f}`, 3-seed mean `{q3_tr['v6_3seed_paired_delta']:+.4f}`, ECE `0.1435 -> {q3_tr['v6_ece']:.4f}`) vs Qwen2 (`{q2_tr['v4_f1']:.4f} -> {q2_tr['v6_f1']:.4f}`, `Δ={q2_tr['delta_f1']:+.4f}`, ECE `{q2_tr['v4_ece']:.4f} -> {q2_tr['v6_ece']:.4f}`, 受限于 Stage-1 Oracle 上限 `{q2_tr['stage1_oracle_ceiling']:.4f}`)。",
    ]
    (R91_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R91.md").write_text(md_text.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R91_OK")


if __name__ == "__main__":
    main()
