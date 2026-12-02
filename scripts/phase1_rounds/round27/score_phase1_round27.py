"""Phase 1 Round 27 Independent CPU Scorer (SHA-256 Lock Verified)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
for p in (R13_SCRIPTS, R19_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round19 import eval_track1  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round27-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round27_pre_gt_lock.json").read_text(encoding="utf-8"))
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

    results: Dict[str, Any] = {
        "bf16_base": eval_track1(base_fd, base_n6, fics_gt, nat6_gt, base_fd_sc),
        "r17_armB_step128": eval_track1(
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r17_armB_step128_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        ),
        "r22_armA_step128": eval_track1(
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        ),
        "r22_armA_step128_ng24": eval_track1(
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_ng24_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["reused_locked_files"]["r22_armA_step128_ng24_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        ),
    }

    for t in ("armA_step128", "armA_step128_ng24", "armB_step128", "armB_step128_ng24", "r22_armA_step96_ng24"):
        results[t] = eval_track1(
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r27_{t}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock["raw_inference_files"][f"r27_{t}_nat6"]["path"])),
            fics_gt, nat6_gt, base_fd_sc,
        )

    (ART_DIR / "phase1_round27_qwen3_scored.json").write_text(
        json.dumps({"schema_version": "phase1_round27_qwen3_scored_v1", "results": results}, indent=2) + "\n", encoding="utf-8"
    )
    print("R27_SCORING_OK")


if __name__ == "__main__":
    main()
