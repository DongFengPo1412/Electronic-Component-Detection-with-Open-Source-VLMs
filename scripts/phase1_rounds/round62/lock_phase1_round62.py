"""Pre-GT SHA-256 lock for Round 62 (48 JSONL files across 12 targets x 4 suites)."""
from __future__ import annotations

import pathlib
import sys
import time

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)
from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RAW_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round62-20261129\raw")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round62-20261129")

TARGETS = [
    "r62_refv4_u14_v2_ens8_p48_a65_r58",
    "r62_tta12_v4_u10_ens8_p48_a65",
    "r62_tta12_v3_u8_ens8_p52",
    "r62_tta12_v4_u14_ens8_p48_a65_r58",
    "r62_tta12_v5_u14_ens8hr_p45_a60_r55",
    "r62_tta12_v4_u14_ens8hr_p46_a62_r55",
    "r62_tta12_v4_u8_ens8hr_p50",
    "r62_tta12_v4_u10_ens10cal_p42_a58",
    "r62_tta12_v4_u14_ens10cal_p42_a58_r52",
    "r62_tta12_v5_u14_ens10cal_p40_a55_r50",
    "r62_tta12_v4_u14_ens10w_p45_a60_r55",
    "r62_tta12_v4_u8_ens10w_p48",
]
SUITES = ["fics_dev6", "nat6", "fpic_extra6", "phone2"]


def main() -> None:
    files = {}
    for t in TARGETS:
        for s in SUITES:
            p = RAW_DIR / f"stage1_qwen3_r62_{t}_{s}.jsonl"
            assert p.exists(), f"Missing {p}"
            files[f"{t}:{s}"] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    lock = {
        "schema_version": "phase1_round62_pre_gt_lock_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gt_read_during_inference": False,
        "count": len(files),
        "files": files,
    }
    write_json(ART_DIR / "phase1_round62_pre_gt_lock.json", lock)
    print(f"R62_PRE_GT_LOCK_OK files={len(files)}", flush=True)


if __name__ == "__main__":
    main()
