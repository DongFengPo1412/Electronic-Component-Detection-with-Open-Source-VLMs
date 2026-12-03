"""Phase 1 Round 41 Protocol Builder: Semantic-Focused Token Weighting + Multi-Adapter WBF Ensembles."""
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
R39_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round39-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round41-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round41-20261129")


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

    ens_inputs = {}
    for m in ("r22_unm_fastcons85", "r27_unm_fastcons85", "r35B128_unm_fastcons85"):
        for suite in ("fics_dev6", "nat6"):
            p = R39_RAW / f"stage1_qwen3_r39_{m}_{suite}.jsonl"
            assert p.exists(), f"Missing R39 input: {p}"
            ens_inputs[f"{m}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    proto_obj = {
        "schema_version": "phase1_round41_frozen_protocol_v1",
        "unmerged_peft": True,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha, "updates": 128, "micro_steps": 256},
        "arms": {
            "armA_r41_sem_ew10": {"empty_loss_weight": 1.0, "label_weight": 2.5, "coord_weight": 1.5, "syntax_weight": 0.5, "peak_lr": 1.5e-5, "min_lr": 3.0e-6, "warmup": 8},
            "armB_r41_sem_ew15": {"empty_loss_weight": 1.5, "label_weight": 2.5, "coord_weight": 1.5, "syntax_weight": 0.5, "peak_lr": 1.5e-5, "min_lr": 3.0e-6, "warmup": 8},
        },
        "ensembles": {
            "ens3_unm_cons2": {"members": ["r22_unm_fastcons85", "r27_unm_fastcons85", "r35B128_unm_fastcons85"], "cluster_iou": 0.45, "min_votes": 2, "nms_same_iou": 0.45, "nms_cross_iou": 0.65},
            "ens2_r22_r27_cons2": {"members": ["r22_unm_fastcons85", "r27_unm_fastcons85"], "cluster_iou": 0.45, "min_votes": 2, "nms_same_iou": 0.45, "nms_cross_iou": 0.65},
            "ens2_r22_r27_union": {"members": ["r22_unm_fastcons85", "r27_unm_fastcons85"], "cluster_iou": 0.50, "min_votes": 1, "nms_same_iou": 0.50, "nms_cross_iou": 0.70},
        },
        "ensemble_inputs": ens_inputs,
        "fastcons85_params": {
            "six_dedup_iou": 0.85, "single_class_cons_iou": 0.40, "single_class_min_votes": 2,
            "nms_same_iou": 0.45, "nms_cross_iou": 0.65, "no_repeat_ngram_size": 24, "max_new_tokens": 512,
        },
    }
    write_json(ART_DIR / "phase1_round41_frozen_protocol.json", proto_obj)
    print("R41_PROTOCOL_OK arms=2 ensembles=3")


if __name__ == "__main__":
    main()
