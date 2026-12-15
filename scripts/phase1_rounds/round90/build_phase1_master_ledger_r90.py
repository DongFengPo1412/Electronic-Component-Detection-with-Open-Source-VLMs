"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R90).
Also remediates two ledger defects identified prior to R90:
1) Table K (DeepSeek Probe): uses full R88 probe report (mid_vit_b11__mlp, final_vision_model__mlp, post_aligner__mlp vs controls),
   replacing the shrunk Ridge 0.0000 summary with full MLP + Ridge contrast.
2) Table C (Best Pure-VLM Pipelines): adds R90 12-view & 16-view 3-seed Crop7-v6 ensembles, R90 3-seed Crop7-v6 mean +/- std,
   and R88 Crop7-v6 s101 Rot4 at the top of Table C.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R88_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213\phase1_round88_score_report.json")
R89_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213\master_tables_r68_r89.json")
R89_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213\PHASE1_THESIS_EVIDENCE_R68_R89.md")
R90_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213\phase1_round90_score_report.json")
R90_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round90-20261213")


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
    master = json.loads(R89_MASTER_JSON.read_text(encoding="utf-8"))
    r88 = json.loads(R88_REPORT.read_text(encoding="utf-8"))
    r90 = json.loads(R90_REPORT.read_text(encoding="utf-8"))
    assert r88.get("all_dual_scorers_exact") is True
    assert r90.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r90_v1"
    master["sources_sha256"]["r90"] = {"path": str(R90_REPORT), "sha256": file_sha256(R90_REPORT)}

    # Fix 1 (JSON): Store full R88 DeepSeek probe metrics (MLP + Ridge + controls)
    ds_probes = r88["track_a_deepseek_spatial_probe"]["probes"]
    master["round88_additions"]["deepseek_frozen_vision_spatial_probe"] = ds_probes

    # Fix 2 (JSON): Prepend Crop7-v6 top configs into Table C
    v6_s101 = r88["track_b_crop7v6"]["splits"]["qwen3_r88_v6_rot4"]
    v6_s101_ece = r88["track_b_crop7v6"]["ece_10bin"]["qwen3_r88_v6_rot4"]["ece_10bin"]
    v6_12v = r90["arms"]["qwen3_r90_v6_3seed_rot4_ens"]
    v6_12v_ece = r90["ece_10bin"]["qwen3_r90_v6_3seed_rot4_ens"]["ece_10bin"]
    v6_16v = r90["arms"]["qwen3_r90_v6_3seed_plus_v5_ens"]
    v6_16v_ece = r90["ece_10bin"]["qwen3_r90_v6_3seed_plus_v5_ens"]["ece_10bin"]

    old_tc = master["table_c_best_pure_vlm"]
    new_tc = {
        "qwen3_r88_v6_s101_rot4_6fam": _table_c_entry(v6_s101, v6_s101_ece),
        "qwen3_r90_v6_3seed_rot4_12v_6fam": _table_c_entry(v6_12v, v6_12v_ece),
        "qwen3_r90_v6_3seed_plus_v5_16v_6fam": _table_c_entry(v6_16v, v6_16v_ece),
    }
    new_tc.update(old_tc)
    master["table_c_best_pure_vlm"] = new_tc

    # Add Round 90 data & saturation summary
    s3_v6 = r90["three_seed_v6_reproducibility"]
    master["table_i_3seed_saturation_and_stats"]["qwen3_r90_v6_rot4_3seed"] = s3_v6["summary"]
    master["round90_additions"] = {
        "three_seed_v6_reproducibility": s3_v6,
        "ensembles_v6_12v_and_16v": {
            "qwen3_r90_v6_3seed_rot4_ens": _table_c_entry(v6_12v, v6_12v_ece),
            "qwen3_r90_v6_3seed_plus_v5_ens": _table_c_entry(v6_16v, v6_16v_ece),
        },
        "paired_family_bootstrap_10k": r90["paired_family_bootstrap_10k"],
    }
    (R90_ARTIFACTS / "master_tables_r68_r90.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Patch Markdown Ledger
    md_text = R89_MASTER_MD.read_text(encoding="utf-8").replace("R68–R89", "R68–R90")

    # Patch Table C: inject Crop7-v6 rows right after header separator line of Table C
    tc_marker = "| **Qwen3 R87 (`v4 3-seed + v5 16-view`)** |"
    v6_rows_md = "\n".join([
        _table_c_row("Qwen3 R88 (`Crop7-v6 s101 Rot4 4-view`)", v6_s101["6board_dslr_dev_6fam_583gt"], v6_s101_ece),
        _table_c_row("Qwen3 R90 (`Crop7-v6 3-seed + v5 16-view`)", v6_16v["6board_dslr_dev_6fam_583gt"], v6_16v_ece),
        _table_c_row("Qwen3 R90 (`Crop7-v6 3-seed Rot4 12-view`)", v6_12v["6board_dslr_dev_6fam_583gt"], v6_12v_ece),
    ])
    assert tc_marker in md_text, "Could not locate Table C anchor row"
    md_text = md_text.replace(tc_marker, v6_rows_md + "\n" + tc_marker, 1)

    # Patch Table K DeepSeek Probe line (replaces linear Ridge 0.0000 with full MLP + Ridge mechanism explanation)
    old_ds_line_prefix = "- **DeepSeek 冻结视觉空间探针 (`§5.3.2` 诊断，非原生检测)**:"
    p_mid = ds_probes["mid_vit_b11__mlp"]
    p_fin = ds_probes["final_vision_model__mlp"]
    p_al = ds_probes["post_aligner__mlp"]
    p_sh = ds_probes["final_vision_model__mlp__shuffled_patch"]
    p_rnd = ds_probes["final_vision_model__mlp__random_label"]
    p_rdg = ds_probes["final_vision_model__ridge"]
    new_ds_line = (
        f"- **DeepSeek 冻结视觉空间探针 (`§5.3.2` 诊断，非原生检测)**: "
        f"`mid_vit_b11__mlp` 达到 `mean_iou={p_mid['mean_iou']:.4f}` (`IoU>=0.25={p_mid['iou25_hits']}/24`, `R²_cx={p_mid['r2_cx']}, R²_cy={p_mid['r2_cy']}`, `r_hflip={p_mid['pearson_r_cx_hflip']}`), "
        f"`final_vision_model__mlp` `mean_iou={p_fin['mean_iou']:.4f}` (`R²_cx={p_fin['r2_cx']}, r_hflip={p_fin['pearson_r_cx_hflip']}`), "
        f"`post_aligner__mlp` `mean_iou={p_al['mean_iou']:.4f}`；而控制组完全崩塌（`shuffled_patch={p_sh['mean_iou']:.4f}`, `random_label={p_rnd['mean_iou']:.4f}`；高维 `36,864`-dim 线性 Ridge 因正则收缩退化为 `[w,h]` 坍缩 `mean_iou={p_rdg['mean_iou']:.4f}`）。"
        f"证据表明冻结视觉主干仍保留局部空间拓扑，瓶颈在 LLM 密集多目标坐标自回归解码。"
    )
    patched_lines = []
    found_ds = False
    for ln in md_text.splitlines():
        if ln.startswith(old_ds_line_prefix):
            patched_lines.append(new_ds_line)
            found_ds = True
        else:
            patched_lines.append(ln)
    assert found_ds, "Could not locate Table K DeepSeek probe line to remediate"

    # Append Table M (Round 90)
    sum_v6 = s3_v6["summary"]
    bt_r87 = r90["paired_family_bootstrap_10k"]["r90_v6_3seed_ens_vs_r87_v4_3seed_ens"]
    bt_16 = r90["paired_family_bootstrap_10k"]["r90_v6_3seed_plus_v5_vs_r87_v4_3seed_plus_v5"]
    bt_s101 = r90["paired_family_bootstrap_10k"]["r90_v6_3seed_ens_vs_r88_s101_v6_rot4"]
    r_s202 = r90["arms"]["qwen3_r90_v6_s202_rot4"]["6board_dslr_dev_6fam_583gt"]
    r_s303 = r90["arms"]["qwen3_r90_v6_s303_rot4"]["6board_dslr_dev_6fam_583gt"]
    d12 = v6_12v["6board_dslr_dev_6fam_583gt"]
    d16 = v6_16v["6board_dslr_dev_6fam_583gt"]

    extra_md = [
        "",
        "## 表 M（Round 90 新增与台账修正）：`Crop7-v6` 三种子复现（`s101/s202/s303`）、12/16 视集成与饱和度检验",
        "",
        f"- **台账修正**: 已修正表 K 中 DeepSeek 空间探针统计口径（补入 `mid_vit_b11__mlp` / `final_vision_model__mlp` 与随机控制组对照），并将 `Crop7-v6` 正式纳入表 C。",
        f"- **Crop7-v6 3 种子单模型均值±标准差 (`DSLR_DEV_6FAM`, 583 GT)**: `Micro-F1 = {sum_v6['f1_6fam']['mean']:.4f} ± {sum_v6['f1_6fam']['sample_std']:.4f}` (`s101={v6_s101['6board_dslr_dev_6fam_583gt']['micro_iou50']['f1']:.4f}`, `s202={r_s202['micro_iou50']['f1']:.4f}`, `s303={r_s303['micro_iou50']['f1']:.4f}`), `5-fresh = {sum_v6['f1_5fresh']['mean']:.4f} ± {sum_v6['f1_5fresh']['sample_std']:.4f}`, `Macro-F1 = {sum_v6['macro_f1']['mean']:.4f} ± {sum_v6['macro_f1']['sample_std']:.4f}`, `Micro-AP50 = {sum_v6['micro_ap50']['mean']:.4f} ± {sum_v6['micro_ap50']['sample_std']:.4f}`, `ECE = {sum_v6['ece']['mean']:.4f} ± {sum_v6['ece']['sample_std']:.4f}`, `Pure-BG FP = {sum_v6['pure_bg_fp']['mean']:.1f} ± {sum_v6['pure_bg_fp']['sample_std']:.1f}`。",
        f"- **配对种子纯净增益 (`v6 - v4`, 同提案/同超参/同种子)**: `ΔMicro-F1 = {sum_v6['delta_f1_vs_matched_v4']['mean']:+.4f} ± {sum_v6['delta_f1_vs_matched_v4']['sample_std']:.4f}` (`{sum_v6['delta_f1_vs_matched_v4']['values']}`); 3/3 种子均超 matched `v4` >+0.015? `{sum_v6['all_3_seeds_beat_v4_by_015']}`, Pure-BG FP 降幅>=40%? `{sum_v6['all_3_seeds_cut_pure_bg_40pct']}`, ECE<0.08? `{sum_v6['all_3_seeds_ece_lt_008']}`。",
        f"- **多视/多种子集成与 10k Bootstrap (`N=6`)**: 12 视 `v6 3-seed` 集成 `Micro-F1 = {d12['micro_iou50']['f1']:.4f}` (`Macro={d12['macro_f1']:.4f}`, `ECE={v6_12v_ece:.4f}`, vs R87 `v4 3-seed` `Δ={bt_r87['pooled_delta_micro_f1']:+.4f}`, `win/tie/loss={bt_r87['win_tie_loss']}`, 95% CI=`{bt_r87['bootstrap_10000_ci95']}`, `excl0={bt_r87['bootstrap_excludes_zero']}`; vs `s101` 单种子 `Δ={bt_s101['pooled_delta_micro_f1']:+.4f}`)；16 视 `v6 3-seed + v5` 集成 `Micro-F1 = {d16['micro_iou50']['f1']:.4f}` (`Macro={d16['macro_f1']:.4f}`, vs R87 16v `Δ={bt_16['pooled_delta_micro_f1']:+.4f}`, 95% CI=`{bt_16['bootstrap_10000_ci95']}`)。",
    ]
    (R90_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R90.md").write_text("\n".join(patched_lines + extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R90_OK")


if __name__ == "__main__":
    main()
