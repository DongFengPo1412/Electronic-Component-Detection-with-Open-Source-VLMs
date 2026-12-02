"""Phase 1 Round 29 CPU Protocol Builder: Verify R22 Schedule & R22/R27/R28 Step-128 Adapters."""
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
R27_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")
R28_RECEIPT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129\raw\stage1_qwen3_r28_armA_r28_ew125_train_receipt.json")

SHARED_INIT_SHA = "68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round29-20261129")


def verify_ckpt(receipt_p: pathlib.Path, step_key: str) -> dict:
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    assert rec["init_adapter_sha256"] == SHARED_INIT_SHA, f"{receipt_p.name} init_adapter_sha256 mismatch"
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
    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == r22_proto["schedule"]["sha256"], "R22 schedule SHA mismatch"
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
        "r22_armA_step128": verify_ckpt(R22_RECEIPT, "step_128"),
        "r27_armA_step128": verify_ckpt(R27_RECEIPT, "step_128"),
        "r28_armA_step128": verify_ckpt(R28_RECEIPT, "step_128"),
    }

    proto_obj = {
        "schema_version": "phase1_round29_frozen_protocol_v1",
        "schedule": {
            "path": str(R22_SCHED),
            "sha256": sched_sha,
            "updates": len(steps),
            "micro_steps": len(micro_steps),
            "category_counts": dict(cat_counts),
        },
        "shared_soup_init_adapter_sha256": SHARED_INIT_SHA,
        "frozen_adapters": frozen_adapters,
        "arms": {
            "armA_r29_llm_merger": {
                "llm_lora_count": 196,
                "merger_lora_count": 8,
                "vit_lora_count": 0,
            },
            "armB_r29_llm_merger_vit2": {
                "llm_lora_count": 196,
                "merger_lora_count": 8,
                "vit_lora_count": 8,
            },
        },
    }
    write_json(ART_DIR / "phase1_round29_frozen_protocol.json", proto_obj)
    print("R29_PROTOCOL_OK")


if __name__ == "__main__":
    main()
