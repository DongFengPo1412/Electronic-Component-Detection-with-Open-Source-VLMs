"""Phase 1 Round 43 Protocol Builder: Independent-Seed Diversity + Unmerged @768 Decode Headroom."""
from __future__ import annotations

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

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round43-20261129")


def _load_ckpt_ref(receipt_path: pathlib.Path) -> dict:
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_128"]
    w_p = pathlib.Path(ckpt["weights_file"])
    assert w_p.exists() and sha256_file(w_p) == ckpt["weights_sha256"]
    return {
        "receipt_path": str(receipt_path),
        "receipt_sha256": sha256_file(receipt_path),
        "dir": ckpt["dir"],
        "weights_file": str(w_p),
        "weights_sha256": ckpt["weights_sha256"],
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA
    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]
    all_ms = [ms for st in steps for ms in st["micro_steps"]]
    assert len(steps) == 128 and len(all_ms) == 256
    assert sum(1 for ms in all_ms if ms["category"] == "empty") == 64
    assert sum(1 for ms in all_ms if ms["category"] != "empty") == 192
    assert all(ms["target_text"] == "[]" for ms in all_ms if ms["category"] == "empty")

    proto_obj = {
        "schema_version": "phase1_round43_frozen_protocol_v1",
        "unmerged_peft": True,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha, "updates": 128, "micro_steps": 256},
        "arms": {
            "armA_r43_s2027_ew15": {
                "seed": 2027,
                "shuffle_steps": True,
                "empty_loss_weight": 1.5,
                "peak_lr": 1.5e-5,
                "min_lr": 3.0e-6,
                "warmup": 8,
            },
            "armB_r43_s2028_ew10": {
                "seed": 2028,
                "shuffle_steps": True,
                "empty_loss_weight": 1.0,
                "peak_lr": 1.5e-5,
                "min_lr": 3.0e-6,
                "warmup": 8,
            },
        },
        "reused_ckpts": {
            "r22": _load_ckpt_ref(R22_RECEIPT),
            "r27": _load_ckpt_ref(R27_RECEIPT),
        },
        "fastcons85_tok768_params": {
            "six_dedup_iou": 0.85,
            "single_class_cons_iou": 0.40,
            "single_class_min_votes": 2,
            "nms_same_iou": 0.45,
            "nms_cross_iou": 0.65,
            "no_repeat_ngram_size": 24,
            "six_max_new_tokens": 768,
            "single_max_new_tokens": 512,
        },
        "ensembles": {
            "ens4_tok768_cons2": {
                "members": ["r22_tok768_fc85", "r27_tok768_fc85", "armA_tok768_fc85", "armB_tok768_fc85"],
                "cluster_iou": 0.45,
                "min_votes": 2,
                "nms_same_iou": 0.45,
                "nms_cross_iou": 0.65,
            },
            "ens4_tok768_cons3": {
                "members": ["r22_tok768_fc85", "r27_tok768_fc85", "armA_tok768_fc85", "armB_tok768_fc85"],
                "cluster_iou": 0.45,
                "min_votes": 3,
                "nms_same_iou": 0.45,
                "nms_cross_iou": 0.65,
            },
            "ens2_r22_r27_tok768_cons2": {
                "members": ["r22_tok768_fc85", "r27_tok768_fc85"],
                "cluster_iou": 0.45,
                "min_votes": 2,
                "nms_same_iou": 0.45,
                "nms_cross_iou": 0.65,
            },
        },
    }
    write_json(ART_DIR / "phase1_round43_frozen_protocol.json", proto_obj)
    print(f"R43_PROTOCOL_OK arms={len(proto_obj['arms'])} ensembles={len(proto_obj['ensembles'])}")


if __name__ == "__main__":
    main()
