"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R88):
Extends master_tables_r68_r87.json & PHASE1_THESIS_EVIDENCE_R68_R87.md with Round 88
(DeepSeek Frozen-Vision Spatial Probe, Qwen3 Stage-1 Hard-Mined Crop7-v6 & Symmetric Qwen2 Oracle).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R87_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213\master_tables_r68_r87.json")
R87_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213\PHASE1_THESIS_EVIDENCE_R68_R87.md")
R88_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213\phase1_round88_score_report.json")
R88_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213")


def main() -> None:
    master = json.loads(R87_MASTER_JSON.read_text(encoding="utf-8"))
    r88 = json.loads(R88_REPORT.read_text(encoding="utf-8"))
    assert r88.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r88_v1"
    master["sources_sha256"]["r88"] = {"path": str(R88_REPORT), "sha256": file_sha256(R88_REPORT)}
    master["round88_additions"] = {
        "deepseek_frozen_vision_spatial_probe": r88["track_a_deepseek_spatial_probe"],
        "qwen3_r88_crop7v6_hardmine": r88["track_b_crop7v6"],
        "qwen2_r88_oracle_and_error_decomp": r88["track_c_qwen2_oracle_decomposition"],
    }
    (R88_ARTIFACTS / "master_tables_r68_r88.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    base_md = R87_MASTER_MD.read_text(encoding="utf-8").replace("R68–R87", "R68–R88")
    probes = r88["track_a_deepseek_spatial_probe"]["probes"]
    fv_r = probes["final_vision_model__ridge"]
    fv_sp = probes["final_vision_model__ridge__shuffled_patch"]
    v6 = r88["track_b_crop7v6"]["splits"]["qwen3_r88_v6_rot4"]["6board_dslr_dev_6fam_583gt"]
    tri = r88["track_b_crop7v6"]["splits"]["qwen3_r88_v4_v5_v6_triblend"]["6board_dslr_dev_6fam_583gt"]
    ed_v6 = r88["track_b_crop7v6"]["error_decomposition"]["arm_error_decomposition"]["qwen3_r88_v6_rot4"]
    q2o = r88["track_c_qwen2_oracle_decomposition"]

    extra_md = [
        "",
        "## 表 K（Round 88 新增）：DeepSeek 冻结视觉空间探针、Stage-1 困难负样本蒸馏 `Crop7-v6` 与 Qwen2 对称 Oracle 瓶颈对比",
        "",
        f"- **DeepSeek 冻结视觉空间探针 (`§5.3.2` 诊断，非原生检测)**: `final_vision_model` 线性读出达到 `mean_iou={fv_r['mean_iou']:.4f}` (`R²_cx={fv_r['r2_cx']}, R²_cy={fv_r['r2_cy']}, r_hflip={fv_r['pearson_r_cx_hflip']}`)，而打乱 Patch 控制降至 `mean_iou={fv_sp['mean_iou']:.4f}` —— 直接定位“冻结视觉特征已编码部分局部空间拓扑，瓶颈在密集多目标 LLM 坐标自回归解码”。",
        f"- **Qwen3 真实 Stage-1 困难负样本微调 `Crop7-v6` (`583 GT`)**: `v6_rot4` 达 `TP={v6['micro_iou50']['tp']}/583, FP={v6['micro_iou50']['fp']}, Micro-F1={v6['micro_iou50']['f1']:.4f}, Macro-F1={v6['macro_f1']:.4f}`（纯背景误报 `pure_bg_fp={ed_v6['fp_causes'].get('pure_background_lt01', 0)}`）；三尺度集成 `v4+v5+v6` 达 **`Micro-F1={tri['micro_iou50']['f1']:.4f}, Macro-F1={tri['macro_f1']:.4f}, AP50={tri['coco_ap']['micro_AP50']:.4f}`**。",
        f"- **Qwen2 vs Qwen3 对称 Oracle 上界拆解 (`583 GT`)**: Qwen2 Stage-1 `GeomTP={q2o['stage1_geom_1to1_tp']}/583 ({q2o['stage1_geom_recall']*100:.2f}%)`, **Oracle 上界 F1=`{q2o['oracle_stage2_f1_ceiling_at_frozen_proposals']:.4f}`**（对比 Qwen3 `489/583 = 83.88%`, Oracle 上界 `0.9123`）。",
    ]
    (R88_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R88.md").write_text(base_md.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R88_OK")


if __name__ == "__main__":
    main()
