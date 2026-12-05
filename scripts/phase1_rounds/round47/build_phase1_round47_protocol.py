"""Phase 1 Round 47 Protocol Builder: Unmerged Liberation of Pre-R39 Schedule-Diverse Adapters + In-Distribution 0+180 Dual-Scan."""
from __future__ import annotations

import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

CKPT_RECEIPTS = {
    "r23": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round23-20261129\raw\stage1_qwen3_r23_clean320_lr14e5_train_receipt.json"),
    "r28A": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129\raw\stage1_qwen3_r28_armA_r28_ew125_train_receipt.json"),
    "r38A": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round38-20261129\raw\stage1_qwen3_r38_armA_r38_ga4_rot180_ew10_train_receipt.json"),
    "r38B": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round38-20261129\raw\stage1_qwen3_r38_armB_r38_ga4_rot180_ew15_train_receipt.json"),
}

R43_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round47-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round47-20261129")


def _load_ckpt_ref(receipt_path: pathlib.Path) -> dict:
    assert receipt_path.exists(), f"Missing receipt: {receipt_path}"
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    ckpt = rec["saved_checkpoints"]["step_128"]
    w_p = pathlib.Path(ckpt["weights_file"])
    assert w_p.exists() and sha256_file(w_p) == ckpt["weights_sha256"], f"Weight SHA mismatch: {w_p}"
    return {
        "receipt_path": str(receipt_path),
        "receipt_sha256": sha256_file(receipt_path),
        "dir": ckpt["dir"],
        "weights_file": str(w_p),
        "weights_sha256": ckpt["weights_sha256"],
        "deltaW_fro": ckpt.get("deltaW_fro"),
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    ckpts = {k: _load_ckpt_ref(p) for k, p in CKPT_RECEIPTS.items()}

    r43_inputs = {}
    for alias, r43_name in (("r22", "r22"), ("r27", "r27"), ("r43A", "armA")):
        for suite in ("fics_dev6", "nat6"):
            p = R43_RAW / f"stage1_qwen3_r43_{r43_name}_tok768_fc85_{suite}.jsonl"
            assert p.exists(), f"Missing R43 input: {p}"
            r43_inputs[f"{alias}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    ensembles = {
        "r38_rot4v_cons2": {
            "six_members": ["r38A_0", "r38A_180", "r38B_0", "r38B_180"],
            "single_members": ["r38A_0", "r38B_0"],
            "min_votes": 2, "single_min_votes": 2,
        },
        "r38_rot4v_cons3": {
            "six_members": ["r38A_0", "r38A_180", "r38B_0", "r38B_180"],
            "single_members": ["r38A_0", "r38B_0"],
            "min_votes": 3, "single_min_votes": 2,
        },
        "ens4_upright_div_cons2": {
            "six_members": ["r22", "r27", "r28A_0", "r23_0"],
            "single_members": ["r22", "r27", "r28A_0", "r23_0"],
            "min_votes": 2, "single_min_votes": 2,
        },
        "ens4_upright_div_cons3": {
            "six_members": ["r22", "r27", "r28A_0", "r23_0"],
            "single_members": ["r22", "r27", "r28A_0", "r23_0"],
            "min_votes": 3, "single_min_votes": 2,
        },
        "ens6_grand_cons3": {
            "six_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0"],
            "single_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0"],
            "min_votes": 3, "single_min_votes": 3,
        },
        "ens6_grand_cons4": {
            "six_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0"],
            "single_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0"],
            "min_votes": 4, "single_min_votes": 3,
        },
        "ens7_grand_rot_cons3": {
            "six_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0", "r38B_0"],
            "single_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0", "r38B_0"],
            "min_votes": 3, "single_min_votes": 3,
        },
        "ens7_grand_rot_cons4": {
            "six_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0", "r38B_0"],
            "single_members": ["r22", "r27", "r43A", "r28A_0", "r23_0", "r38A_0", "r38B_0"],
            "min_votes": 4, "single_min_votes": 3,
        },
    }

    proto_obj = {
        "schema_version": "phase1_round47_frozen_protocol_v1",
        "unmerged_peft": True,
        "ckpts": ckpts,
        "r43_inputs": r43_inputs,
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
        "ensemble_params": {"cluster_iou": 0.45, "nms_same_iou": 0.45, "nms_cross_iou": 0.65},
        "ensembles": ensembles,
    }
    write_json(ART_DIR / "phase1_round47_frozen_protocol.json", proto_obj)
    print(f"R47_PROTOCOL_OK ckpts={len(ckpts)} r43_inputs={len(r43_inputs)} ensembles={len(ensembles)}")


if __name__ == "__main__":
    main()
