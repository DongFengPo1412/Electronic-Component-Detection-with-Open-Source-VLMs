"""Phase 1 Round 31 CPU Protocol Builder: Verify R22 Schedule & R30 Frozen Checkpoints."""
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
R30_ARMA_REC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round30-20261129\raw\stage1_qwen3_r30_armA_r30_r32_a64_train_receipt.json")
R30_ARMB_REC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round30-20261129\raw\stage1_qwen3_r30_armB_r30_2ep_lr1e5_train_receipt.json")

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round31-20261129")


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

    frozen_adapters = {
        "r30_armA_step128": verify_ckpt(R30_ARMA_REC, "step_128"),
        "r30_armB_step192": verify_ckpt(R30_ARMB_REC, "step_192"),
    }

    proto_obj = {
        "schema_version": "phase1_round31_frozen_protocol_v1",
        "schedule": {
            "path": str(R22_SCHED),
            "sha256": r22_sha,
            "updates": len(steps),
            "micro_steps": len(micro_steps),
            "category_counts": dict(cat_counts),
        },
        "frozen_adapters": frozen_adapters,
        "arms": {
            "armA_r31_r32_lr10e5": {"r": 32, "lora_alpha": 64, "peak_lr": 1.0e-5, "min_lr": 2.0e-6, "warmup": 8},
            "armB_r31_r32_lr12e5": {"r": 32, "lora_alpha": 64, "peak_lr": 1.2e-5, "min_lr": 2.4e-6, "warmup": 8},
        },
    }
    write_json(ART_DIR / "phase1_round31_frozen_protocol.json", proto_obj)
    print("R31_PROTOCOL_OK")


if __name__ == "__main__":
    main()
