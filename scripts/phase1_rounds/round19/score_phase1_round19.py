"""Phase 1 Round 19 Independent CPU Scorer (Track 1 @512 + Track 2 @1024, SHA-256 Lock Verified)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R16_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round16-20261129\scripts"
for p in (R13_SCRIPTS, R16_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round16 import dedup_rows_diag  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round19-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")


def eval_track1(fd_rows, n6_rows, fics_gt, nat6_gt, base_fics_sc) -> Dict[str, Any]:
    fd_sc = score_qwen3_suite(fd_rows, fics_gt)
    n6_sc = score_qwen3_suite(n6_rows, nat6_gt)
    gate_pass = (
        fd_sc["six_class"]["small_lt48_strict_tp"] > base_fics_sc["six_class"]["small_lt48_strict_tp"]
        and fd_sc["six_class"]["f1"] > base_fics_sc["six_class"]["f1"]
        and fd_sc["absent"]["fp_boxes"] <= 2
        and n6_sc["six_class"]["f1"] >= 0.2513
        and n6_sc["absent"]["fp_boxes"] <= 2
        and n6_sc["six_class"]["duplicates"] <= 5
    )
    return {
        "fics_dev6": fd_sc,
        "nat6": n6_sc,
        "diag_dedup_iou85": {
            "fics_dev6_six": score_qwen3_suite(dedup_rows_diag(fd_rows), fics_gt)["six_class"],
            "nat6_six": score_qwen3_suite(dedup_rows_diag(n6_rows), nat6_gt)["six_class"],
        },
        "gate_pass": gate_pass,
    }


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round19_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock["raw_inference_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"
    for k, info in lock["reused_locked_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Reused lock SHA mismatch: {k}"

    fics_gt = json.loads(FICS_DEV6_GT.read_text(encoding="utf-8"))
    nat6_gt = json.loads(NAT6_GT.read_text(encoding="utf-8"))

    r5_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
    r6_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    base_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
    base_n6 = [r for r in (r5_base + r6_base) if r["case_id"] in nat6_gt]
    base_fd_sc = score_qwen3_suite(base_fd, fics_gt)

    track1 = {
        "bf16_base": eval_track1(base_fd, base_n6, fics_gt, nat6_gt, base_fd_sc),
        "r17_armB_step128": eval_track1(
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        ),
        "r18_step192": eval_track1(
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r18_step192_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r18_step192_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        ),
    }
    for t in ("r19_step160", "r19_step192"):
        track1[t] = eval_track1(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        )

    track2 = {}
    ref_512 = {"bf16_base_1024": track1["bf16_base"], "r17_armB_step128_1024": track1["r17_armB_step128"]}
    for t in ("bf16_base_1024", "r17_armB_step128_1024"):
        fd_rows = load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_fics_dev6_six"]["path"]))
        n6_rows = load_jsonl(pathlib.Path(lock["raw_inference_files"][f"{t}_nat6_six"]["path"]))
        fd_six = score_qwen3_suite(fd_rows, fics_gt)["six_class"]
        n6_six = score_qwen3_suite(n6_rows, nat6_gt)["six_class"]
        track2[t] = {
            "fics_dev6_six": fd_six,
            "nat6_six": n6_six,
            "diag_dedup_iou85": {
                "fics_dev6_six": score_qwen3_suite(dedup_rows_diag(fd_rows), fics_gt)["six_class"],
                "nat6_six": score_qwen3_suite(dedup_rows_diag(n6_rows), nat6_gt)["six_class"],
            },
            "delta_vs_512": {
                "fics_dev6_f1_delta": round(fd_six["f1"] - ref_512[t]["fics_dev6"]["six_class"]["f1"], 4),
                "nat6_f1_delta": round(n6_six["f1"] - ref_512[t]["nat6"]["six_class"]["f1"], 4),
            },
        }

    (ART_DIR / "phase1_round19_qwen3_scored.json").write_text(
        json.dumps({"schema_version": "phase1_round19_qwen3_scored_v1", "track1_512": track1, "track2_1024": track2}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("R19_SCORING_OK")


if __name__ == "__main__":
    main()
