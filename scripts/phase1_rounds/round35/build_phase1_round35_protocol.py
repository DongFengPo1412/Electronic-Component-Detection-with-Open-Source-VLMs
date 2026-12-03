"""Phase 1 Round 35 Protocol Builder: Verify R22 clean256_dense Schedule & R22/R27 Receipts."""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"

R22_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")
R27_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round35-20261129")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA, f"R22_SCHED SHA mismatch: {sched_sha} != {EXPECTED_R22_SHA}"

    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]
    assert len(steps) == 128, f"Expected 128 steps, got {len(steps)}"
    all_ms = [ms for st in steps for ms in st["micro_steps"]]
    assert len(all_ms) == 256, f"Expected 256 micro_steps, got {len(all_ms)}"

    for ms in all_ms:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"], f"Tile SHA mismatch: {ms['sample_id']}"
        if ms["category"] == "empty":
            assert ms["target_text"] == "[]", f"Empty format mismatch on {ms['sample_id']}"

    trans_emp_count = sum(1 for ms in all_ms if ms["category"] == "empty" and ms["task"] == "transistor")
    other_emp_count = sum(1 for ms in all_ms if ms["category"] == "empty" and ms["task"] != "transistor")
    pos_count = sum(1 for ms in all_ms if ms["category"] != "empty")
    assert trans_emp_count == 11 and other_emp_count == 53 and pos_count == 192, (
        f"Unexpected counts: trans_emp={trans_emp_count}, other_emp={other_emp_count}, pos={pos_count}"
    )

    cat_counts = dict(collections.Counter(ms["category"] for ms in all_ms))
    tgt_counts = dict(collections.Counter(ms["task"] for ms in all_ms if ms["category"] == "target"))
    emp_counts = dict(collections.Counter(ms["task"] for ms in all_ms if ms["category"] == "empty"))

    frozen_receipts = {}
    for name, rp in (("r22", R22_RECEIPT), ("r27", R27_RECEIPT)):
        rec = json.loads(rp.read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_128"]
        w_p = pathlib.Path(ckpt["weights_file"])
        assert w_p.exists() and sha256_file(w_p) == ckpt["weights_sha256"], f"{name} step_128 weights SHA mismatch"
        frozen_receipts[name] = {
            "receipt_path": str(rp),
            "receipt_sha256": sha256_file(rp),
            "step_128_dir": ckpt["dir"],
            "step_128_weights_file": str(w_p),
            "step_128_weights_sha256": ckpt["weights_sha256"],
        }

    proto_obj = {
        "schema_version": "phase1_round35_frozen_protocol_v1",
        "schedule": {
            "path": str(R22_SCHED),
            "sha256": sched_sha,
            "updates": len(steps),
            "micro_steps": len(all_ms),
            "category_counts": cat_counts,
            "target_class_counts": tgt_counts,
            "empty_class_counts": emp_counts,
            "trans_emp_count": trans_emp_count,
            "other_emp_count": other_emp_count,
            "pos_count": pos_count,
        },
        "arms": {
            "armA_r35_ew10_trans25": {
                "empty_transistor_weight": 2.5,
                "empty_other_weight": 1.0,
                "pos_weight": 1.0,
                "coord_digit_weight": 1.0,
            },
            "armB_r35_coord15_trans25": {
                "empty_transistor_weight": 2.5,
                "empty_other_weight": 1.3,
                "pos_weight": 1.0,
                "coord_digit_weight": 1.5,
            },
        },
        "frozen_control_receipts": frozen_receipts,
    }
    write_json(ART_DIR / "phase1_round35_frozen_protocol.json", proto_obj)
    print(f"R35_PROTOCOL_OK trans_emp={trans_emp_count} other_emp={other_emp_count} pos={pos_count}")


if __name__ == "__main__":
    main()
