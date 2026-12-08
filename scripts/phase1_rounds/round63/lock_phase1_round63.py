"""Pre-GT SHA-256 lock for Round 63 (48 JSONL files across 12 targets x 4 suites)."""
from __future__ import annotations

import pathlib
import sys
import time

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)
from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RAW_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129\raw")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round63-20261129")

TARGETS = [
    "r63_tta8_obj_veronly_u14",
    "r63_tta8_obj_verref_u14",
    "r63_tta8_tribal_u10_p52_a68",
    "r63_tta8_tribal_u8_p55",
    "r63_tta8_tribal_u14_p52_a68_r62",
    "r63_tta8_tribal_u14_hr_p50",
    "r63_tta8_trispec_u14_p52",
    "r63_tta8_trispec_u14_hr_p48",
    "r63_tta12_tribal_u14_p52",
    "r63_tta12_tribal_u14_hr_p48",
    "r63_tta12_trispec_u14_p52",
    "r63_tta8_joint_tribal_u14_p46",
]
SUITES = ["fics_dev6", "nat6", "fpic_extra6", "phone2"]


def main() -> None:
    files = {}
    for t in TARGETS:
        for s in SUITES:
            p = RAW_DIR / f"stage1_qwen3_r63_{t}_{s}.jsonl"
            assert p.exists(), f"Missing {p}"
            files[f"{t}:{s}"] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    lock = {
        "schema_version": "phase1_round63_pre_gt_lock_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gt_read_during_inference": False,
        "count": len(files),
        "files": files,
    }
    write_json(ART_DIR / "phase1_round63_pre_gt_lock.json", lock)
    print(f"R63_PRE_GT_LOCK_OK files={len(files)}", flush=True)


if __name__ == "__main__":
    main()
