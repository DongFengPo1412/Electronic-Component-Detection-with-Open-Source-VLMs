"""Phase 1 Round 39 Protocol Builder: Verify 5 Unmerged PEFT Checkpoints & Freeze fastcons85."""
from __future__ import annotations

import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RECEIPTS = {
    "r22_unm": ("step_128", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")),
    "r27_unm": ("step_128", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")),
    "r38A96_unm": ("step_96", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round38-20261129\raw\stage1_qwen3_r38_armA_r38_ga4_rot180_ew10_train_receipt.json")),
    "r38B96_unm": ("step_96", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round38-20261129\raw\stage1_qwen3_r38_armB_r38_ga4_rot180_ew15_train_receipt.json")),
    "r35B128_unm": ("step_128", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129\raw\stage1_qwen3_r35_armB_r35_coord15_trans25_train_receipt.json")),
}

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round39-20261129")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    frozen_ckpts = {}
    targets = []
    for name, (step_k, rp) in RECEIPTS.items():
        rec = json.loads(rp.read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"][step_k]
        w_p = pathlib.Path(ckpt["weights_file"])
        assert w_p.exists() and sha256_file(w_p) == ckpt["weights_sha256"], f"{name} {step_k} weights SHA mismatch"
        frozen_ckpts[name] = {
            "receipt_path": str(rp),
            "receipt_sha256": sha256_file(rp),
            "step_key": step_k,
            "deltaW_fro": ckpt["deltaW_fro"],
            "dir": ckpt["dir"],
            "weights_file": str(w_p),
            "weights_sha256": ckpt["weights_sha256"],
        }
        targets.extend([f"{name}_ng24", f"{name}_fastcons85"])

    proto_obj = {
        "schema_version": "phase1_round39_frozen_protocol_v1",
        "unmerged_peft": True,
        "bfloat16_merge_bug_note": "Calling merge_and_unload() in bfloat16 on deltaW_fro~0.75 causes 82.9% relative error and zeroes 83.3% of entries; R39 runs exact unmerged PeftModel.",
        "frozen_checkpoints": frozen_ckpts,
        "fastcons85_params": {
            "six_dedup_iou": 0.85,
            "single_class_cons_iou": 0.40,
            "single_class_min_votes": 2,
            "nms_same_iou": 0.45,
            "nms_cross_iou": 0.65,
            "no_repeat_ngram_size": 24,
            "max_new_tokens": 512,
        },
        "targets": targets,
    }
    write_json(ART_DIR / "phase1_round39_frozen_protocol.json", proto_obj)
    print(f"R39_PROTOCOL_OK bundles={len(frozen_ckpts)} targets={len(targets)}")


if __name__ == "__main__":
    main()
