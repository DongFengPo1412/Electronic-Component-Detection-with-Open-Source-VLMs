"""Phase 1 Round 45 Protocol Builder: Unmerged 2x2 Quad-Tile Zoom (448->768) + Multi-Scale Pure-CE Consensus."""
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
    "r43A": pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw\stage1_qwen3_r43_armA_r43_s2027_ew15_train_receipt.json"),
}

R43_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw")
R44_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round45-20261129")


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

    global_files = {}
    for k, r43_name in (("r22", "r22"), ("r27", "r27"), ("r43A", "armA")):
        for suite in ("fics_dev6", "nat6"):
            p = R43_RAW / f"stage1_qwen3_r43_{r43_name}_tok768_fc85_{suite}.jsonl"
            assert p.exists(), f"Missing R43 global file: {p}"
            global_files[f"{k}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}
        for suite in ("fpic_extra6", "phone2"):
            p = R44_RAW / f"stage1_qwen3_r44_{k}_tok768_fc85_{suite}.jsonl"
            assert p.exists(), f"Missing R44 global file: {p}"
            global_files[f"{k}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    ens3_ce_files = {}
    for suite in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
        p = R44_RAW / f"stage1_qwen3_r44_ens3_ce_tok768_cons2_{suite}.jsonl"
        assert p.exists(), f"Missing R44 ens3_ce file: {p}"
        ens3_ce_files[suite] = {"path": str(p), "sha256": sha256_file(p)}

    fusion_targets = [
        "r22_unm_quad448",
        "r27_unm_quad448",
        "r43A_unm_quad448",
        "ens3_quad448_cons2",
        "ms6_ce_cons2",
        "ms6_ce_cons3",
        "ms6_ce_cons4",
        "ms_scale_router",
    ]

    proto_obj = {
        "schema_version": "phase1_round45_frozen_protocol_v1",
        "unmerged_peft": True,
        "ckpts": ckpts,
        "global_files": global_files,
        "ens3_ce_files": ens3_ce_files,
        "quad_params": {
            "tile_frac": 448.0 / 768.0,
            "cut_margin": 6.0,
            "max_tile_box_ratio": 0.85,
            "max_new_tokens": 512,
            "no_repeat_ngram_size": 24,
            "per_adapter_cluster_iou": 0.50,
            "nms_same_iou": 0.45,
            "nms_cross_iou": 0.65,
            "ens_cluster_iou": 0.45,
            "router_global_min_px": 48.0,
            "router_quad_max_px": 96.0,
        },
        "fusion_targets": fusion_targets,
    }
    write_json(ART_DIR / "phase1_round45_frozen_protocol.json", proto_obj)
    print(f"R45_PROTOCOL_OK ckpts={len(ckpts)} global_files={len(global_files)} fusion_targets={len(fusion_targets)}")


if __name__ == "__main__":
    main()
