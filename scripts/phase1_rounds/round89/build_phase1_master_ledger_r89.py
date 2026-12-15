"""Programmatic Phase 1 Master Thesis Evidence Ledger Generator (R68-R89)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from dual_scorers_r68 import file_sha256  # noqa: E402

R88_MASTER_JSON = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213\master_tables_r68_r88.json")
R88_MASTER_MD = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213\PHASE1_THESIS_EVIDENCE_R68_R88.md")
R89_REPORT = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213\phase1_round89_score_report.json")
R89_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round89-20261213")


def main() -> None:
    master = json.loads(R88_MASTER_JSON.read_text(encoding="utf-8"))
    r89 = json.loads(R89_REPORT.read_text(encoding="utf-8"))
    assert r89.get("all_dual_scorers_exact") is True

    master["schema_version"] = "phase1_master_tables_r68_r89_v1"
    master["sources_sha256"]["r89"] = {"path": str(R89_REPORT), "sha256": file_sha256(R89_REPORT)}
    master["round89_additions"] = {
        "rob90_v6": r89["track_a_rob90_v6"],
        "fpic12_bf16_v6": r89["track_a_fpic12_bf16_v6"],
        "nl60_v6": r89["track_a_nl60_v6"],
        "v6_paired_bootstrap_ci": r89["track_a_v6_paired_bootstrap"],
        "qwen2_sub448_s20": r89["track_b_qwen2_sub448_s20"],
    }
    (R89_ARTIFACTS / "master_tables_r68_r89.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    base_md = R88_MASTER_MD.read_text(encoding="utf-8").replace("R68–R88", "R68–R89")
    rob = r89["track_a_rob90_v6"]["qwen3_r89_rob_v6_rot4"]
    fp = r89["track_a_fpic12_bf16_v6"]["qwen3_r89_fpic12_bf16_v6_rot4"]["fpic12_189gt"]
    nl_s = r89["track_a_nl60_v6"]["qwen3_r89_nl_v6_2stage_scoped"]
    nl_c = r89["track_a_nl60_v6"]["qwen3_r89_nl_v6_cpu_filter"]
    bt = r89["track_a_v6_paired_bootstrap"]["r88_v6_rot4_vs_r84_v4_rot4_s101"]
    q2_sub = r89["track_b_qwen2_sub448_s20"]["qwen2_r89_s20_sub448_2stage"]
    extra_md = [
        "",
        "## 表 L（Round 89 新增）：`Crop7-v6` 全压力集泛化验证、10k 配对 Bootstrap 显著性与 `Qwen2` Sub-448 尺度消融",
        "",
        f"- **R89 `Rob90` (`Crop7-v6 Rot4`)**: `clean={rob['clean']['f1']:.4f}`, `blur={rob['blur_sigma1_5']['f1']:.4f}`, `jpeg={rob['jpeg_q25']['f1']:.4f}`, `lowlight={rob['lowlight_glare']['f1']:.4f}`, `persp={rob['perspective_tilt']['f1']:.4f}`。",
        f"- **R89 `FPIC12 BF16` & `NL60` (`Crop7-v6`)**: `FPIC12` `Micro-F1={fp['micro_iou50']['f1']:.4f}` (`Macro={fp['macro_f1']:.4f}`); `NL60` Direct Scoped `F1={nl_s['overall']['f1']:.4f}` (`leaks={nl_s['unauth_leaks']}`), Path F CPU Filter **`F1={nl_c['overall']['f1']:.4f}`**。",
        f"- **10,000 次家族配对 Bootstrap 检验 (`R88 v6` vs `R84 v4`, `N=6`)**: `ΔMicro-F1 = {bt['pooled_delta_micro_f1']:+.4f}` (`win/tie/loss={bt['win_tie_loss']}`, 95% CI=`{bt['bootstrap_10000_ci95']}`, `excludes_zero={bt['bootstrap_excludes_zero']}`)。",
        f"- **Qwen2 `2x2` `448px` 子切片消融 (`s20_front`, 111 GT)**: `F1={q2_sub['micro_iou50']['f1']:.4f}, GeomTP={q2_sub['geom_1to1_tp']}/111`。",
    ]
    (R89_ARTIFACTS / "PHASE1_THESIS_EVIDENCE_R68_R89.md").write_text(base_md.rstrip() + "\n" + "\n".join(extra_md) + "\n", encoding="utf-8")
    print("MASTER_LEDGER_R68_R89_OK")


if __name__ == "__main__":
    main()
