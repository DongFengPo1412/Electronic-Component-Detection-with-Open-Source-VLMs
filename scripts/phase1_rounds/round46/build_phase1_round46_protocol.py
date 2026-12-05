"""Phase 1 Round 46 Protocol Builder: 5-Seed Pure-CE ew=1.5 Expansion + Resolution-Aware 8-View Multi-Scale Unified Pure-VLM."""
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
R44_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw")
R45_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round46-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round46-20261129")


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

    global_reused = {}
    for k, r43_name in (("r22", "r22"), ("r27", "r27"), ("r43A", "armA")):
        for suite in ("fics_dev6", "nat6"):
            p = R43_RAW / f"stage1_qwen3_r43_{r43_name}_tok768_fc85_{suite}.jsonl"
            assert p.exists(), f"Missing global R43: {p}"
            global_reused[f"{k}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}
        for suite in ("fpic_extra6", "phone2"):
            p = R44_RAW / f"stage1_qwen3_r44_{k}_tok768_fc85_{suite}.jsonl"
            assert p.exists(), f"Missing global R44: {p}"
            global_reused[f"{k}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    quad_reused = {}
    for qt in ("r22_unm_quad448", "r27_unm_quad448", "r43A_unm_quad448", "ens3_quad448_cons2"):
        for suite in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
            p = R45_RAW / f"stage1_qwen3_r45_{qt}_{suite}.jsonl"
            assert p.exists(), f"Missing quad R45: {p}"
            quad_reused[f"{qt}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    ensemble_targets = [
        "ens5_ce_tok768_cons2",
        "ens5_ce_tok768_cons3",
        "ens5_ce_tok768_cons4",
        "ms8_ce_cons4",
        "ms8_ce_cons5",
        "unified_res_cons4",
        "unified_res_ce3_q3",
    ]

    proto_obj = {
        "schema_version": "phase1_round46_frozen_protocol_v1",
        "unmerged_peft": True,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha, "updates": 128, "micro_steps": 256},
        "arms": {
            "armA_r46_s2029_ew15": {
                "seed": 2029, "shuffle_steps": True, "empty_loss_weight": 1.5,
                "peak_lr": 1.5e-5, "min_lr": 3.0e-6, "warmup": 8,
            },
            "armB_r46_s2030_ew15": {
                "seed": 2030, "shuffle_steps": True, "empty_loss_weight": 1.5,
                "peak_lr": 1.5e-5, "min_lr": 3.0e-6, "warmup": 8,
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
        "global_reused": global_reused,
        "quad_reused": quad_reused,
        "ensemble_params": {
            "cluster_iou": 0.45,
            "nms_same_iou": 0.45,
            "nms_cross_iou": 0.65,
            "highres_threshold_px": 1024,
            "small_quad_max_px": 56.0,
        },
        "ensemble_targets": ensemble_targets,
    }
    write_json(ART_DIR / "phase1_round46_frozen_protocol.json", proto_obj)
    print(f"R46_PROTOCOL_OK arms={len(proto_obj['arms'])} global_reused={len(global_reused)} quad_reused={len(quad_reused)} ensembles={len(ensemble_targets)}")


if __name__ == "__main__":
    main()
