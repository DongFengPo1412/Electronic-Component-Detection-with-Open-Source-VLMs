"""Phase 1 Round 28 CPU Protocol Builder: Verify R22/R25 Schedules & Frozen Track 2 Adapters."""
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
R25_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round25-20261129\phase1_round25_frozen_protocol.json")
R25_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129\train_schedule_qwen3_r25_rebal256.json")

R27_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")
R25_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129\raw\stage1_qwen3_r25_armB_r25_rebal_drop10_wd002_train_receipt.json")

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round28-20261129")


def verify_schedule(sched_p: pathlib.Path, expected_sha: str, label: str) -> dict:
    sched_sha = sha256_file(sched_p)
    assert sched_sha == expected_sha, f"{label} schedule SHA mismatch"
    sched = json.loads(sched_p.read_text(encoding="utf-8"))
    steps = sched["steps"]
    assert len(steps) == 128, f"{label} expected 128 steps"
    micro_steps = [ms for st in steps for ms in st["micro_steps"]]
    assert len(micro_steps) == 256, f"{label} expected 256 micro_steps"
    cat_counts = collections.Counter(ms["category"] for ms in micro_steps)
    assert cat_counts == {"six": 128, "target": 64, "empty": 64}, f"{label} unexpected categories: {cat_counts}"
    for ms in micro_steps:
        assert ms["physical_board"] != "pcb_2f_cc_8"
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
    return {
        "path": str(sched_p),
        "sha256": sched_sha,
        "updates": len(steps),
        "micro_steps": len(micro_steps),
        "category_counts": dict(cat_counts),
    }


def verify_ckpt(receipt_p: pathlib.Path, step_key: str) -> dict:
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"][step_key]
    w_p = pathlib.Path(ckpt["weights_file"])
    c_p = pathlib.Path(ckpt["dir"]) / "adapter_config.json"
    assert sha256_file(w_p) == ckpt["weights_sha256"], f"{receipt_p.name} {step_key} weights SHA mismatch"
    assert sha256_file(c_p) == ckpt["config_sha256"], f"{receipt_p.name} {step_key} config SHA mismatch"
    return {
        "receipt_path": str(receipt_p),
        "step_key": step_key,
        "dir": ckpt["dir"],
        "weights_file": ckpt["weights_file"],
        "weights_sha256": ckpt["weights_sha256"],
        "config_sha256": ckpt["config_sha256"],
        "deltaW_fro": ckpt["deltaW_fro"],
    }


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    r22_proto = json.loads(R22_PROTO.read_text(encoding="utf-8"))
    r25_proto = json.loads(R25_PROTO.read_text(encoding="utf-8"))

    r22_info = verify_schedule(R22_SCHED, r22_proto["schedule"]["sha256"], "R22")
    r25_info = verify_schedule(R25_SCHED, r25_proto["schedule"]["sha256"], "R25")

    frozen_adapters = {
        "r27_armA_step128": verify_ckpt(R27_RECEIPT, "step_128"),
        "r27_armA_step96": verify_ckpt(R27_RECEIPT, "step_96"),
        "r25_armB_step128": verify_ckpt(R25_RECEIPT, "step_128"),
    }

    proto_obj = {
        "schema_version": "phase1_round28_frozen_protocol_v1",
        "schedules": {
            "r22_clean256_dense": r22_info,
            "r25_rebal256": r25_info,
        },
        "frozen_adapters": frozen_adapters,
        "arms": {
            "armA_r28_ew125": {
                "schedule_key": "r22_clean256_dense",
                "empty_loss_weight": 1.25,
                "pos_loss_weight": 1.0,
            },
            "armB_r28_rebal_ew15": {
                "schedule_key": "r25_rebal256",
                "empty_loss_weight": 1.5,
                "pos_loss_weight": 1.0,
            },
        },
    }
    write_json(ART_DIR / "phase1_round28_frozen_protocol.json", proto_obj)
    print("R28_PROTOCOL_OK")


if __name__ == "__main__":
    main()
