"""Final verification and handoff generator for Round 69 DSLR smoke package."""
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
from dual_scorers_r68 import CANONICAL_SIX, file_sha256

R69_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213")
REPO_ROOT = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs")


def build_handoff(summary: Dict[str, Any], split_reg: Dict[str, Any], pre_lock: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Phase 1 Round 69 — 3-Model Base DSLR (W/T) Smoke & Calibration Handoff",
        "",
        "## 1. Execution & Protocol Summary",
        "- **Scope**: Zero-shot base BF16 inference across `Qwen2-VL-2B-Instruct`, `DeepSeek-VL-1.3B-Chat`, and `Qwen3-VL-2B-Instruct` in strictly isolated subprocesses (`1` model per process, offline HF caches).",
        f"- **Smoke Boards**: `s18_front` (36 GT, sparse; ROI + 18 tiles @ `768×768`) and `s20_front` (111 GT, dense, 6 classes; ROI + 35 tiles @ `768×768`), totaling **55 VLM calls/model** (2 `W` + 53 `T`).",
        f"- **Pre-GT Lock**: `gt_read_during_inference={pre_lock['gt_read_during_inference']}`, `predictions.jsonl` SHA-256=`{pre_lock['artifacts']['predictions.jsonl']['sha256'][:16]}...`.",
        f"- **Dual Scorer Parity**: `all_dual_scorers_exact={summary['all_dual_scorers_exact']}` (`repo_r41` == `cleanroom_v1`, 0 discrepancies).",
        "- **Sealed Holdouts Untouched**: " + ", ".join(sorted(FORBIDDEN_SEALED_BOARDS)),
        "",
        "## 2. Combined 2-Board Smoke Results (s18_front + s20_front, 147 GT)",
        "",
        "| Config | Mode | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | IoU>=0.75 TP | Class-Agnostic 1-to-1 TP | Trunc>=512 Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg_id, info in sorted(summary["configs"].items()):
        comb = info["combined_2board"]
        m = comb["micro_iou50"]
        cost = info["cost_telemetry"]
        lines.append(
            f"| `{cfg_id}` | {info['mode']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {comb['macro_f1']:.4f} | "
            f"{comb['iou75']['tp']} | {comb['geom_1to1_tp']} | {cost['trunc_512_rate']:.2%} |"
        )

    lines.extend(["", "## 3. Per-Board & Weak-Class Breakdown (`s18_front` vs `s20_front`)", ""])
    lines.append("| Config | Board | GT | TP | FP | FN | Micro-F1 | Weak Classes TP (`inductor`/`diode`/`transistor`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for cfg_id, info in sorted(summary["configs"].items()):
        for sid in ("s18_front", "s20_front"):
            b = info["per_board"][sid]
            m = b["micro_iou50"]
            weak_str = ", ".join(
                f"{cls}:{b['per_class'][cls]['tp']}/{b['per_class'][cls]['gt']}"
                for cls in ("inductor", "diode", "transistor")
            )
            lines.append(
                f"| `{cfg_id}` | `{sid}` | {b['gt_total']} | {m['tp']} | {m['fp']} | {m['fn']} | {m['f1']:.4f} | {weak_str} |"
            )

    lines.extend(
        [
            "",
            "## 4. Latency, VRAM, Visual Token & Runtime Diagnostics",
            "",
            "| Config | Calls | Load (s) | Infer (s) | Avg GPU s/call | Peak VRAM (MiB) | Projected 6-Board `DSLR_DEV_6FAM` Time (min) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cfg_id, info in sorted(summary["configs"].items()):
        c = info["cost_telemetry"]
        lines.append(
            f"| `{cfg_id}` | {c['calls']} | {c['load_s']:.2f} | {c['gpu_s_total']:.2f} | "
            f"{c['avg_gpu_s_per_call']:.3f} | {c['peak_vram_mib']:.1f} | {c['proj_tableA_6board_min']:.2f} |"
        )

    calib = summary["r70_budget_calibration"]
    diag = summary["diagnostics"]
    lines.extend(
        [
            "",
            f"- **Qwen2 `patch_embed` Pre-Hook**: `float_verified={diag['qwen2_patch_embed_float_verified']}`, dtypes={diag['qwen2_patch_embed_dtypes']}.",
            f"- **DeepSeek W-mode `expand2square`**: {diag['deepseek_w_expand2square']}",
            f"- **DSLR Split Registry**: `DSLR_DEV_6FAM` = {len(split_reg['splits']['DSLR_DEV_6FAM'])} boards across {split_reg['physical_family_count_by_split']['DSLR_DEV_6FAM']} unique physical families (0 train-family overlap).",
            "",
            "## 5. Round 70 Calibration Recommendation",
            f"- Projected full 6-board `DSLR_DEV_6FAM` (`W` + `T` = `6 + 506` calls/model, all 3 models): **{calib['table_a_6board_total_est_min_all3_W_and_T']} min ({calib['table_a_6board_total_est_hours']} h)**.",
            f"- Max `512`-token truncation rate across configs: **{calib['max_trunc_512_rate']:.2%}** -> Recommended `max_new_tokens` for Round 70 Table A: **{calib['recommend_max_new_tokens_r70']}**.",
            "- **Visual Overlays**: Saved 12 inspection PNGs in `overlays/` (`{side_id}_{config_id}_overlay.png`).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    required_files = [
        R69_ARTIFACTS / "protocol.json",
        R69_ARTIFACTS / "dslr_split_registry_r69.json",
        R69_ARTIFACTS / "pre_gt_lock.json",
        R69_ARTIFACTS / "calls.jsonl",
        R69_ARTIFACTS / "predictions.jsonl",
        R69_ARTIFACTS / "results.csv",
        R69_ARTIFACTS / "costs.csv",
        R69_ARTIFACTS / "matches.csv",
        R69_ARTIFACTS / "r69_smoke_summary.json",
    ]
    for p in required_files:
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty deliverable: {p}")

    overlays = sorted((R69_ARTIFACTS / "overlays").glob("*.png"))
    if len(overlays) != 12:
        raise AssertionError(f"Expected 12 overlay PNGs, got {len(overlays)}")

    summary = json.loads((R69_ARTIFACTS / "r69_smoke_summary.json").read_text(encoding="utf-8"))
    split_reg = json.loads((R69_ARTIFACTS / "dslr_split_registry_r69.json").read_text(encoding="utf-8"))
    pre_lock = json.loads((R69_ARTIFACTS / "pre_gt_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((R69_ARTIFACTS / "protocol.json").read_text(encoding="utf-8"))

    assert summary["all_dual_scorers_exact"] is True
    assert pre_lock["gt_read_during_inference"] is False

    # Sealed-board non-touch audit across outputs
    for p_check in (
        R69_ARTIFACTS / "calls.jsonl",
        R69_ARTIFACTS / "predictions.jsonl",
        R69_ARTIFACTS / "results.csv",
        R69_ARTIFACTS / "matches.csv",
    ):
        txt = p_check.read_text(encoding="utf-8")
        for b in FORBIDDEN_SEALED_BOARDS:
            if f'"{b}"' in txt or f'"{b}_' in txt or f",{b}_" in txt or f",{b}," in txt:
                raise AssertionError(f"Sealed board {b} leaked into {p_check}")

    # Check main repo remained read-only
    git_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        text=True,
        encoding="utf-8",
    ).strip()
    for ln in git_out.splitlines():
        if not ln.startswith("?? ") or "round67" not in ln:
            raise AssertionError(f"Unexpected main repo modification: {ln}")

    handoff_md = build_handoff(summary, split_reg, pre_lock)
    handoff_path = R69_ARTIFACTS / "handoff.md"
    handoff_path.write_text(handoff_md, encoding="utf-8")

    # Update protocol.json completion status
    protocol["status"] = "COMPLETED"
    protocol["deliverable_sha256"] = {
        p.name: file_sha256(p)
        for p in required_files + [handoff_path]
        if p.name != "protocol.json"
    }
    (R69_ARTIFACTS / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"R69_DSLR_SMOKE_OK deliverables={len(required_files) + 1} overlays={len(overlays)}")


if __name__ == "__main__":
    main()
