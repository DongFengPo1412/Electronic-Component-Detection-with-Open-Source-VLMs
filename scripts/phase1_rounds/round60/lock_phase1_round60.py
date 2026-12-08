"""Pre-GT SHA-256 lock for Round 60 (48 JSONL files across 12 targets x 4 suites)."""
from __future__ import annotations

import pathlib
import sys
import time

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)
from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RAW_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\raw")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129")

TARGETS = [
    "r60_u10_v3_ens8hr_p48_a65",
    "r60_u10_v3_ens8hr_p46_a62",
    "r60_u10_v4_ens8_p45_a60",
    "r60_u10_v3_u8only_ens8hr_p50",
    "r60_u14_v3_ens8_p48_a65_r65",
    "r60_u14_v3_ens8_p48_a65_r58",
    "r60_u14_v3_ens8hr_p48_a65_r65",
    "r60_u14_v3_ens8hr_p48_a65_r58",
    "r60_u14_v3_ens8hr_p46_a62_r55",
    "r60_u14_v4_ens8hr_p45_a60_r55",
    "r60_u14_v2_u8r_ens8hr_p52_r62",
    "r60_u14_v3_ens8hr_wbf_p48",
]
SUITES = ["fics_dev6", "nat6", "fpic_extra6", "phone2"]


def main() -> None:
    files = {}
    for t in TARGETS:
        for s in SUITES:
            p = RAW_DIR / f"stage1_qwen3_r60_{t}_{s}.jsonl"
            assert p.exists(), f"Missing {p}"
            files[f"{t}:{s}"] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    lock = {
        "schema_version": "phase1_round60_pre_gt_lock_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gt_read_during_inference": False,
        "count": len(files),
        "files": files,
    }
    write_json(ART_DIR / "phase1_round60_pre_gt_lock.json", lock)
    print(f"R60_PRE_GT_LOCK_OK files={len(files)}", flush=True)


if __name__ == "__main__":
    main()
