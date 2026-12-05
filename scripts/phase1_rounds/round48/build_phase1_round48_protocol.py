"""Phase 1 Round 48 Protocol Builder: Multimodal Vision + DeepStack-Merger + LLM LoRA Adaptation."""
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
R43_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round48-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round48-20261129")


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

    r43_inputs = {}
    for alias, r43_name in (("r22", "r22"), ("r27", "r27"), ("r43A", "armA")):
        for suite in ("fics_dev6", "nat6"):
            p = R43_RAW / f"stage1_qwen3_r43_{r43_name}_tok768_fc85_{suite}.jsonl"
            assert p.exists(), f"Missing R43 input: {p}"
            r43_inputs[f"{alias}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    ensembles = {
        "ens2_vis_tok768_cons2": {"members": ["r48A", "r48B"], "min_votes": 2, "single_min_votes": 2},
        "ens4_llm_vis_cons2": {"members": ["r22", "r27", "r48A", "r48B"], "min_votes": 2, "single_min_votes": 2},
        "ens4_llm_vis_cons3": {"members": ["r22", "r27", "r48A", "r48B"], "min_votes": 3, "single_min_votes": 2},
        "ens5_llm_vis_cons2": {"members": ["r22", "r27", "r43A", "r48A", "r48B"], "min_votes": 2, "single_min_votes": 3},
        "ens5_llm_vis_cons3": {"members": ["r22", "r27", "r43A", "r48A", "r48B"], "min_votes": 3, "single_min_votes": 3},
    }

    proto_obj = {
        "schema_version": "phase1_round48_frozen_protocol_v1",
        "unmerged_peft": True,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha, "updates": 128, "micro_steps": 256},
        "arms": {
            "armA_r48_llm_merger_ew15": {
                "target_modules": r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2))$",
                "expected_vis_modules": 8,
                "seed": 20261122,
                "empty_loss_weight": 1.5,
                "peak_lr": 1.5e-5,
                "min_lr": 3.0e-6,
                "warmup": 8,
            },
            "armB_r48_llm_vis_all_ew15": {
                "target_modules": r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$",
                "expected_vis_modules": 104,
                "seed": 20261122,
                "empty_loss_weight": 1.5,
                "peak_lr": 1.5e-5,
                "min_lr": 3.0e-6,
                "warmup": 8,
            },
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
        "r43_inputs": r43_inputs,
        "ensemble_params": {"cluster_iou": 0.45, "nms_same_iou": 0.45, "nms_cross_iou": 0.65},
        "ensembles": ensembles,
    }
    write_json(ART_DIR / "phase1_round48_frozen_protocol.json", proto_obj)
    print(f"R48_PROTOCOL_OK arms={len(proto_obj['arms'])} r43_inputs={len(r43_inputs)} ensembles={len(ensembles)}")


if __name__ == "__main__":
    main()
