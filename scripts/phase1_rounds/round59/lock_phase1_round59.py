"""Pre-GT SHA-256 lock for Round 59 (48 JSONL files across 12 targets x 4 suites)."""
from __future__ import annotations

import pathlib
import sys
import time

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)
from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RAW_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129\raw")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round59-20261129")

TARGETS = [
    "r59_tta8_v1_u8_ens8_p55",
    "r59_tta8_v1_u10_ens8_a70",
    "r59_tta8_v1_u10_ens8_p50_a65",
    "r59_tta8_v2_u8_ens8_p52",
    "r59_tta8_v2_u10_ens8_p52_a68",
    "r59_tta8_v3_u10_ens8_p48_a65",
    "r59_tta8_v2_u10_ens8hr_p52_a68",
    "r59_tta8_vgate_u8_ens8",
    "r59_tta8_vgate_u10_ens8",
    "r59_tta8_v2_u10_wbf_p52_a68",
    "r59_hier_tta8_fb54_u8_p52",
    "r59_hier_tta8_fb54_u10_p52_a68",
]
SUITES = ["fics_dev6", "nat6", "fpic_extra6", "phone2"]


def main() -> None:
    files = {}
    for t in TARGETS:
        for s in SUITES:
            p = RAW_DIR / f"stage1_qwen3_r59_{t}_{s}.jsonl"
            assert p.exists(), f"Missing {p}"
            files[f"{t}:{s}"] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    lock = {
        "schema_version": "phase1_round59_pre_gt_lock_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gt_read_during_inference": False,
        "count": len(files),
        "files": files,
    }
    write_json(ART_DIR / "phase1_round59_pre_gt_lock.json", lock)
    print(f"R59_PRE_GT_LOCK_OK files={len(files)}", flush=True)


if __name__ == "__main__":
    main()
