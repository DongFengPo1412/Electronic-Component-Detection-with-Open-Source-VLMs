"""Phase 1 Round 30 CPU Protocol Builder: Verify R22 Schedule, Build Deterministic 2-Epoch Schedule, Verify Frozen Adapters."""
from __future__ import annotations

import collections
import copy
import json
import pathlib
import random
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

R22_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129\phase1_round22_frozen_protocol.json")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
R22_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")
R27_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round30-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round30-20261129")
R30_2EP_SCHED = CACHE_DIR / "train_schedule_qwen3_r30_clean256_2ep.json"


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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    r22_proto = json.loads(R22_PROTO.read_text(encoding="utf-8"))
    r22_sha = sha256_file(R22_SCHED)
    assert r22_sha == r22_proto["schedule"]["sha256"], "R22 schedule SHA mismatch"

    r22_sched = json.loads(R22_SCHED.read_text(encoding="utf-8"))
    r22_steps = r22_sched["steps"]
    assert len(r22_steps) == 128
    r22_ms = [ms for st in r22_steps for ms in st["micro_steps"]]
    assert len(r22_ms) == 256
    for ms in r22_ms:
        assert ms["physical_board"] != "pcb_2f_cc_8"
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]

    # Build deterministic 2-epoch schedule
    epoch1 = copy.deepcopy(r22_steps)
    ep2_pool = copy.deepcopy(r22_ms)
    random.Random(20261130).shuffle(ep2_pool)
    epoch2 = [
        {"update_step": 129 + i, "micro_steps": [ep2_pool[2 * i], ep2_pool[2 * i + 1]]}
        for i in range(128)
    ]
    steps_2ep = epoch1 + epoch2
    assert len(steps_2ep) == 256
    all_ms_2ep = [ms for st in steps_2ep for ms in st["micro_steps"]]
    assert len(all_ms_2ep) == 512
    cats_2ep = collections.Counter(ms["category"] for ms in all_ms_2ep)
    assert cats_2ep == {"six": 256, "target": 128, "empty": 128}, f"Unexpected 2ep categories: {cats_2ep}"
    assert all(ms["physical_board"] != "pcb_2f_cc_8" for ms in all_ms_2ep)

    write_json(R30_2EP_SCHED, {"schema_version": "r30_clean256_2ep_v1", "seed": 20261130, "steps": steps_2ep})
    r30_2ep_sha = sha256_file(R30_2EP_SCHED)

    frozen_adapters = {
        "r22_armA_step128": verify_ckpt(R22_RECEIPT, "step_128"),
        "r27_armA_step128": verify_ckpt(R27_RECEIPT, "step_128"),
    }

    proto_obj = {
        "schema_version": "phase1_round30_frozen_protocol_v1",
        "schedules": {
            "r22_clean256_dense": {"path": str(R22_SCHED), "sha256": r22_sha, "updates": 128, "micro_steps": 256},
            "r30_clean256_2ep": {"path": str(R30_2EP_SCHED), "sha256": r30_2ep_sha, "updates": 256, "micro_steps": 512},
        },
        "frozen_adapters": frozen_adapters,
        "arms": {
            "armA_r30_r32_a64": {
                "schedule_key": "r22_clean256_dense", "r": 32, "lora_alpha": 64, "weight_decay": 0.0,
                "peak_lr": 1.5e-5, "min_lr": 3.0e-6, "warmup": 8, "save_steps": [96, 128],
            },
            "armB_r30_2ep_lr1e5": {
                "schedule_key": "r30_clean256_2ep", "r": 16, "lora_alpha": 32, "weight_decay": 0.01,
                "peak_lr": 1.0e-5, "min_lr": 1.5e-6, "warmup": 16, "save_steps": [192, 256],
            },
        },
    }
    write_json(ART_DIR / "phase1_round30_frozen_protocol.json", proto_obj)
    print("R30_PROTOCOL_OK")


if __name__ == "__main__":
    main()
