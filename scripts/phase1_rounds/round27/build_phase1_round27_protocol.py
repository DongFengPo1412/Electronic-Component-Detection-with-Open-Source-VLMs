"""Phase 1 Round 27 CPU Protocol Builder: Verify R22 Schedule & R22 step_96 Adapter."""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

R22_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129\phase1_round22_frozen_protocol.json")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
R22_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round27-20261129")


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    r22_proto = json.loads(R22_PROTO.read_text(encoding="utf-8"))
    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == r22_proto["schedule"]["sha256"], "R22 schedule SHA mismatch"

    sched = json.loads(R22_SCHED.read_text(encoding="utf-8"))
    steps = sched["steps"]
    assert len(steps) == 128
    micro_steps = [ms for st in steps for ms in st["micro_steps"]]
    assert len(micro_steps) == 256
    cat_counts = collections.Counter(ms["category"] for ms in micro_steps)
    assert cat_counts == {"six": 128, "target": 64, "empty": 64}, f"Unexpected categories: {cat_counts}"
    for ms in micro_steps:
        assert ms["physical_board"] != "pcb_2f_cc_8"
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]

    rec = json.loads(R22_RECEIPT.read_text(encoding="utf-8"))
    step96 = rec["saved_checkpoints"]["step_96"]
    w_p = pathlib.Path(step96["weights_file"])
    c_p = pathlib.Path(step96["dir"]) / "adapter_config.json"
    assert sha256_file(w_p) == step96["weights_sha256"], "R22 step_96 weights SHA mismatch"
    assert sha256_file(c_p) == step96["config_sha256"], "R22 step_96 config SHA mismatch"

    proto_obj = {
        "schema_version": "phase1_round27_frozen_protocol_v1",
        "schedule": {
            "path": str(R22_SCHED),
            "sha256": sched_sha,
            "updates": len(steps),
            "micro_steps": len(micro_steps),
            "category_counts": dict(cat_counts),
        },
        "r22_step96": {
            "receipt_path": str(R22_RECEIPT),
            "dir": step96["dir"],
            "weights_file": step96["weights_file"],
            "weights_sha256": step96["weights_sha256"],
            "config_sha256": step96["config_sha256"],
            "deltaW_fro": step96["deltaW_fro"],
        },
        "arms": {
            "armA_r27_ew15": {"empty_loss_weight": 1.5, "pos_loss_weight": 1.0},
            "armB_r27_ew20": {"empty_loss_weight": 2.0, "pos_loss_weight": 1.0},
        },
    }
    write_json(ART_DIR / "phase1_round27_frozen_protocol.json", proto_obj)
    print("R27_PROTOCOL_OK")


if __name__ == "__main__":
    main()
