"""Final verification and handoff generator for Round 70."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
if str(R68_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R68_SCRIPTS))

from guard_r68 import FORBIDDEN_SEALED_BOARDS
from dual_scorers_r68 import file_sha256

R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")
FORBIDDEN_CHECK = FORBIDDEN_SEALED_BOARDS | frozenset({"s31", "s31_front"})


def build_handoff(summary: Dict[str, Any], pre_lock: Dict[str, Any]) -> str:
    arms = summary["arms"]
    cal = summary["s20_calibration_deltas"]
    ds_p = summary["deepseek_boundary_probe"]
    l1 = ds_p["l1_presence"]
    l2 = ds_p["l2_quadrant_shift_flip"]

    lines: List[str] = [
        "# Phase 1 Round 70 — Table A 6-Board `W_roi`, `s20_front` Calibration & DeepSeek L1/L2 Handoff",
        "",
        "## 1. Protocol & Integrity",
        f"- **Pre-GT Lock**: `gt_read_during_inference={pre_lock['gt_read_during_inference']}`, `predictions.jsonl` SHA-256=`{pre_lock['artifacts']['predictions.jsonl']['sha256'][:16]}...`.",
        f"- **Dual Scorer Parity**: `all_dual_scorers_exact={summary['all_dual_scorers_exact']}` (`repo_r41 == cleanroom_v1`, 0 discrepancies).",
        "- **Reserve & Sealed Holdouts Untouched**: " + ", ".join(sorted(FORBIDDEN_CHECK)),
        "",
        "## 2. Table A — 6-Board `DSLR_DEV_6FAM` `W_roi` (6 Unique Physical Families, 583 GT, max_new_tokens=1024)",
        "",
        "| Model Arm | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | IoU>=0.75 TP | Geom 1-to-1 TP | Trunc Rate | Avg GPU s/board |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_id in ("qwen2__W_roi_1024", "deepseek__W_roi_1024", "qwen3__W_roi_1024"):
        a = arms[arm_id]
        m = a["micro_iou50"]
        c = a["cost"]
        lines.append(
            f"| `{arm_id}` | {m['tp']} | {m['fp']} | {m['fn']} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {a['macro_f1']:.4f} | {a['iou75']['tp']} | {a['geom_1to1_tp']} | "
            f"{c['trunc_rate']:.2%} | {c['avg_gpu_s_per_call']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. `s20_front` `T_768` Calibration & Dense-10 Prompt Sensitivity (111 GT on full board)",
            "",
            "| Arm | Scope | TP | FP | FN | Micro-F1 | Macro-F1 | Geom TP | Avg GPU s/tile | Trunc Rate | Proj 506 Tiles (min) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_id in ("qwen3__T768_compact1024", "qwen2__T768_576tok_json", "deepseek__dense10_1shot_json", "deepseek__dense10_ref_det"):
        a = arms[arm_id]
        m = a["micro_iou50"]
        c = a["cost"]
        lines.append(
            f"| `{arm_id}` | {a['gt_total']} GT | {m['tp']} | {m['fp']} | {m['fn']} | {m['f1']:.4f} | {a['macro_f1']:.4f} | "
            f"{a['geom_1to1_tp']} | {c['avg_gpu_s_per_call']:.2f} | {c['trunc_rate']:.2%} | {c['proj_506_tiles_min']} |"
        )

    q3c = cal["qwen3_compact1024_vs_r69"]
    q2c = cal["qwen2_576tok_json_vs_r69"]
    lines.extend(
        [
            "",
            f"- **Qwen3 Compact-1024 vs R69**: F1 `{q3c['r69_f1']:.4f}` -> `{q3c['r70_f1']:.4f}`, trunc=`{q3c['r70_trunc_rate']:.2%}`, avg `{q3c['r70_avg_gpu_s']}s`/tile.",
            f"- **Qwen2 576tok+JSON vs R69**: F1 `{q2c['r69_f1']:.4f}` -> `{q2c['r70_f1']:.4f}`, avg GPU `{q2c['r69_avg_gpu_s']}s` -> `{q2c['r70_avg_gpu_s']}s`/tile, VRAM `{q2c['r69_peak_vram_mib']}` -> `{q2c['r70_peak_vram_mib']}` MiB.",
            f"- **Qwen2 `patch_embed` Pre-Hook**: `float_verified={summary['diagnostics']['qwen2_patch_embed_float_verified']}`, dtypes={summary['diagnostics']['qwen2_patch_embed_dtypes']}.",
            "",
            "## 4. DeepSeek-VL-1.3B-Chat Ability Boundary Probe (Charter §5.3)",
            f"- **L1 Presence (`{l1['total_calls']}` calls)**: real-tile accuracy=`{l1['real_tile_accuracy']:.2%}`, balanced accuracy=`{l1['real_tile_balanced_acc']:.2%}` (pos recall=`{l1['real_tile_pos_recall']:.2%}`, neg spec=`{l1['real_tile_neg_specificity']:.2%}`), blank-control pass=`{l1['blank_control_pass']}`, answers={l1['answer_hist']}.",
            f"- **L2 Quadrant Shift/Flip (`{l2['total_calls']}` calls)**: real/flip accuracy=`{l2['real_or_flip_accuracy']:.2%}` ({l2['real_or_flip_hits']}), paired 3-way consistent=`{l2['paired_3way_consistent']}`, constant-collapse pairs=`{l2['constant_collapse_pairs']}`, blank=`{l2['blank_control_none']}`, answers={l2['answer_hist']}.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    required = [
        R70_ARTIFACTS / "r69_parser_addendum.json",
        R70_ARTIFACTS / "protocol.json",
        R70_ARTIFACTS / "pre_gt_lock.json",
        R70_ARTIFACTS / "calls.jsonl",
        R70_ARTIFACTS / "predictions.jsonl",
        R70_ARTIFACTS / "results.csv",
        R70_ARTIFACTS / "costs.csv",
        R70_ARTIFACTS / "matches.csv",
        R70_ARTIFACTS / "deepseek_boundary_probe.json",
        R70_ARTIFACTS / "r70_summary.json",
    ]
    for p in required:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    summary = json.loads((R70_ARTIFACTS / "r70_summary.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R70_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R70_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))
    assert summary["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False

    for p_check in (
        R70_ARTIFACTS / "calls.jsonl",
        R70_ARTIFACTS / "predictions.jsonl",
        R70_ARTIFACTS / "results.csv",
        R70_ARTIFACTS / "matches.csv",
    ):
        txt = p_check.read_text(encoding="utf-8")
        for b in FORBIDDEN_CHECK:
            if f'"{b}"' in txt or f'"{b}_' in txt or f",{b}_" in txt or f",{b}," in txt:
                raise AssertionError(f"Forbidden/reserve board {b} leaked into {p_check}")

    git_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True, encoding="utf-8"
    ).strip()
    for ln in git_out.splitlines():
        if not ln.startswith("?? ") or "round67" not in ln:
            raise AssertionError(f"Unexpected main repo mutation: {ln}")

    handoff_md = build_handoff(summary, pre_lock)
    handoff_path = R70_ARTIFACTS / "handoff.md"
    handoff_path.write_text(handoff_md, encoding="utf-8")

    protocol["status"] = "COMPLETED"
    protocol["deliverable_sha256"] = {
        p.name: file_sha256(p)
        for p in required + [handoff_path]
        if p.name != "protocol.json"
    }
    (R70_ARTIFACTS / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"R70_TABLEA_W_AND_CALIB_OK deliverables={len(required) + 1}")


if __name__ == "__main__":
    main()
