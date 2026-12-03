"""Phase 1 Round 36 Protocol Builder: Verify Frozen Receipts & Freeze Multi-Scale Quad-Tile Config."""
from __future__ import annotations

import json
import pathlib
import sys

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

RECEIPTS = {
    "r22": ("step_128", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\raw\stage1_qwen3_r22_armA_full7_r16_clean256_train_receipt.json")),
    "r27": ("step_128", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round27-20261129\raw\stage1_qwen3_r27_armA_r27_ew15_train_receipt.json")),
    "r28": ("step_128", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round28-20261129\raw\stage1_qwen3_r28_armA_r28_ew125_train_receipt.json")),
    "r35_armB": ("step_96", pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129\raw\stage1_qwen3_r35_armB_r35_coord15_trans25_train_receipt.json")),
}

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round36-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round36-20261129")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    frozen_ckpts = {}
    for name, (step_k, rp) in RECEIPTS.items():
        rec = json.loads(rp.read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"][step_k]
        w_p = pathlib.Path(ckpt["weights_file"])
        assert w_p.exists() and sha256_file(w_p) == ckpt["weights_sha256"], f"{name} {step_k} weights SHA mismatch"
        frozen_ckpts[name] = {
            "receipt_path": str(rp),
            "receipt_sha256": sha256_file(rp),
            "step_key": step_k,
            "dir": ckpt["dir"],
            "weights_file": str(w_p),
            "weights_sha256": ckpt["weights_sha256"],
        }

    proto_obj = {
        "schema_version": "phase1_round36_frozen_protocol_v1",
        "frozen_checkpoints": frozen_ckpts,
        "quad_configs": {
            "quad512": [[0, 0, 512, 512], [256, 0, 768, 512], [0, 256, 512, 768], [256, 256, 768, 768]],
            "quad448": [[0, 0, 448, 448], [320, 0, 768, 448], [0, 320, 448, 768], [320, 320, 768, 768]],
        },
        "fusion_params": {
            "cut_margin": 6.0,
            "global_min_size": 140.0,
            "tile_max_size": 180.0,
            "same_iou": 0.45,
            "cross_iou": 0.65,
            "no_repeat_ngram_size": 24,
            "max_new_tokens": 512,
        },
        "targets": {
            "r28_quad512_wbf": {"ckpt": "r28", "mode": "quad512"},
            "r28_quad448_wbf": {"ckpt": "r28", "mode": "quad448"},
            "r22_quad512_wbf": {"ckpt": "r22", "mode": "quad512"},
            "r27_quad512_wbf": {"ckpt": "r27", "mode": "quad512"},
            "r35_armB_step96_ng24": {"ckpt": "r35_armB", "mode": "single"},
        },
    }
    write_json(ART_DIR / "phase1_round36_frozen_protocol.json", proto_obj)
    print(f"R36_PROTOCOL_OK targets={len(proto_obj['targets'])}")


if __name__ == "__main__":
    main()
