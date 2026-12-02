"""Phase 1 Round 32 CPU Protocol Builder: Verify R22 Schedule & R22 Step-128 Adapter for 1024-Token Study."""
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

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round32-20261129")


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    r22_proto = json.loads(R22_PROTO.read_text(encoding="utf-8"))
    r22_sha = sha256_file(R22_SCHED)
    assert r22_sha == r22_proto["schedule"]["sha256"], "R22 schedule SHA mismatch"

    sched = json.loads(R22_SCHED.read_text(encoding="utf-8"))
    steps = sched["steps"]
    assert len(steps) == 128
    micro_steps = [ms for st in steps for ms in st["micro_steps"]]
    assert len(micro_steps) == 256
    cat_counts = collections.Counter(ms["category"] for ms in micro_steps)
    assert cat_counts == {"six": 128, "target": 64, "empty": 64}
    for ms in micro_steps:
        assert ms["physical_board"] != "pcb_2f_cc_8"
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]

    rec = json.loads(R22_RECEIPT.read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_128"]
    w_p = pathlib.Path(ckpt["weights_file"])
    c_p = pathlib.Path(ckpt["dir"]) / "adapter_config.json"
    assert sha256_file(w_p) == ckpt["weights_sha256"]
    assert sha256_file(c_p) == ckpt["config_sha256"]

    proto_obj = {
        "schema_version": "phase1_round32_frozen_protocol_v1",
        "processor_size": {"shortest_edge": 1048576, "longest_edge": 1048576},
        "expected_merged_visual_tokens": 1024,
        "schedule": {
            "path": str(R22_SCHED),
            "sha256": r22_sha,
            "updates": len(steps),
            "micro_steps": len(micro_steps),
            "category_counts": dict(cat_counts),
        },
        "r22_step128": {
            "receipt_path": str(R22_RECEIPT),
            "dir": ckpt["dir"],
            "weights_file": ckpt["weights_file"],
            "weights_sha256": ckpt["weights_sha256"],
            "config_sha256": ckpt["config_sha256"],
            "deltaW_fro": ckpt["deltaW_fro"],
        },
        "arms": {
            "armA_r32_vis1024_ew10": {"empty_loss_weight": 1.0, "pos_loss_weight": 1.0},
            "armB_r32_vis1024_ew15": {"empty_loss_weight": 1.5, "pos_loss_weight": 1.0},
        },
    }
    write_json(ART_DIR / "phase1_round32_frozen_protocol.json", proto_obj)
    print("R32_PROTOCOL_OK")


if __name__ == "__main__":
    main()
