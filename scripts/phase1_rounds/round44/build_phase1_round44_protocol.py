"""Phase 1 Round 44 Protocol Builder: Multi-Objective 6-Adapter @768 Consensus + 4-Suite Benchmark."""
from __future__ import annotations

import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

CKPT_RECEIPTS = {
    "r22": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json"),
    "r27": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json"),
    "r35B128": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129\raw\stage1_qwen3_r35_armB_r35_coord15_trans25_train_receipt.json"),
    "r41B": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round41-20261129\raw\stage1_qwen3_r41_armB_r41_sem_ew15_train_receipt.json"),
    "r42A": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round42-20261129\raw\stage1_qwen3_r42_armA_r42_sem20_ew125_train_receipt.json"),
    "r43A": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw\stage1_qwen3_r43_armA_r43_s2027_ew15_train_receipt.json"),
}

R43_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round44-20261129")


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

    r43_track1_inputs = {}
    for alias, r43_name in (
        ("r22_tok768_fc85", "r22_tok768_fc85"),
        ("r27_tok768_fc85", "r27_tok768_fc85"),
        ("r43A_tok768_fc85", "armA_tok768_fc85"),
    ):
        for suite in ("fics_dev6", "nat6"):
            p = R43_RAW / f"stage1_qwen3_r43_{r43_name}_{suite}.jsonl"
            assert p.exists(), f"Missing R43 input: {p}"
            r43_track1_inputs[f"{alias}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    ens5_members = ["r22_tok768_fc85", "r27_tok768_fc85", "r43A_tok768_fc85", "r35B128_tok768_fc85", "r41B_tok768_fc85"]
    ens6_members = ens5_members + ["r42A_tok768_fc85"]

    proto_obj = {
        "schema_version": "phase1_round44_frozen_protocol_v1",
        "unmerged_peft": True,
        "ckpts": ckpts,
        "r43_track1_inputs": r43_track1_inputs,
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
        "track1_ensembles": {
            "ens3_ce_tok768_cons2": {
                "members": ["r22_tok768_fc85", "r27_tok768_fc85", "r43A_tok768_fc85"],
                "cluster_iou": 0.45, "min_votes": 2, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
            "ens5_div_tok768_cons2": {
                "members": ens5_members,
                "cluster_iou": 0.45, "min_votes": 2, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
            "ens5_div_tok768_cons3": {
                "members": ens5_members,
                "cluster_iou": 0.45, "min_votes": 3, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
            "ens6_div_tok768_cons3": {
                "members": ens6_members,
                "cluster_iou": 0.45, "min_votes": 3, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
            "ens6_div_tok768_cons4": {
                "members": ens6_members,
                "cluster_iou": 0.45, "min_votes": 4, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
        },
        "ext_ensembles": {
            "ens3_ce_tok768_cons2": {
                "members": ["r22_tok768_fc85", "r27_tok768_fc85", "r43A_tok768_fc85"],
                "cluster_iou": 0.45, "min_votes": 2, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
            "ens5_div_tok768_cons2": {
                "members": ens5_members,
                "cluster_iou": 0.45, "min_votes": 2, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
            "ens5_div_tok768_cons3": {
                "members": ens5_members,
                "cluster_iou": 0.45, "min_votes": 3, "nms_same_iou": 0.45, "nms_cross_iou": 0.65,
            },
        },
    }
    write_json(ART_DIR / "phase1_round44_frozen_protocol.json", proto_obj)
    print(f"R44_PROTOCOL_OK ckpts={len(ckpts)} track1_ens={len(proto_obj['track1_ensembles'])} ext_ens={len(proto_obj['ext_ensembles'])}")


if __name__ == "__main__":
    main()
