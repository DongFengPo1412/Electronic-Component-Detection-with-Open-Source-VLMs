"""Pre-GT SHA-256 lock for Round 66 (48 JSONL files across 12 targets x 4 suites)."""
from __future__ import annotations

import pathlib
import sys
import time

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)
from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RAW_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round66-20261129\raw")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round66-20261129")

TARGETS = [
    "r66_fast_tierS_r62rot0_den1_rot0",
    "r66_fast_tierS_r62rot0_den1_tta4",
    "r66_fast_tierS2_dualref0_den1_tta2",
    "r66_fast_tierM_med10_den2_tta4",
    "r66_den1_only_u14_v3_rot0",
    "r66_den2_only_u14_v3_p48",
    "r66_ens12den_u8_v2_p52",
    "r66_ens12denhr_u8only_v3_p50",
    "r66_ens12den_u14_v3_p48_a65_r58",
    "r66_ens12denhr_u14_v4_p45_a60_r55",
    "r66_ens12denhr_distinct12_u14_v4",
    "r66_ens12denhr_distinct12_u16strict_v3",
]
SUITES = ["fics_dev6", "nat6", "fpic_extra6", "phone2"]


def main() -> None:
    files = {}
    for t in TARGETS:
        for s in SUITES:
            p = RAW_DIR / f"stage1_qwen3_r66_{t}_{s}.jsonl"
            assert p.exists(), f"Missing {p}"
            files[f"{t}:{s}"] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    lock = {
        "schema_version": "phase1_round66_pre_gt_lock_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gt_read_during_inference": False,
        "count": len(files),
        "files": files,
    }
    write_json(ART_DIR / "phase1_round66_pre_gt_lock.json", lock)
    print(f"R66_PRE_GT_LOCK_OK files={len(files)}", flush=True)


if __name__ == "__main__":
    main()
