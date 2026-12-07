"""Phase 1 Round 53 Protocol Builder (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
for _p in (R12_SCRIPTS,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

R45_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round45-20261129\phase1_round45_frozen_protocol.json")
R51_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round51-20261129\phase1_round51_frozen_protocol.json")
R52_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round52-20261129\phase1_round52_frozen_protocol.json")
R52_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round53-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round53-20261129")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    r45_proto = json.loads(R45_PROTO.read_text(encoding="utf-8"))
    r51_proto = json.loads(R51_PROTO.read_text(encoding="utf-8"))
    r52_proto = json.loads(R52_PROTO.read_text(encoding="utf-8"))

    stage1_ckpts: Dict[str, Dict[str, str]] = {}
    for k in ("r22", "r27"):
        info = r45_proto["ckpts"][k]
        wp = pathlib.Path(info["weights_file"])
        assert wp.exists(), f"Missing Stage-1 weights: {wp}"
        actual_sha = sha256_file(wp)
        assert actual_sha == info["weights_sha256"], f"Stage-1 SHA mismatch: {k}"
        stage1_ckpts[k] = {
            "dir": info["dir"],
            "weights_file": info["weights_file"],
            "weights_sha256": actual_sha,
        }

    r50_refiners: Dict[str, Dict[str, str]] = {}
    for k, info in r51_proto["r50_refiners"].items():
        wp = pathlib.Path(info["weights_file"])
        assert wp.exists(), f"Missing R50 refiner weights: {wp}"
        actual_sha = sha256_file(wp)
        assert actual_sha == info["weights_sha256"], f"R50 refiner SHA mismatch: {k}"
        r50_refiners[k] = {
            "dir": info["dir"],
            "weights_file": info["weights_file"],
            "weights_sha256": actual_sha,
        }

    r49_verifiers: Dict[str, Dict[str, str]] = {}
    for k, info in r51_proto["r49_verifiers"].items():
        wp = pathlib.Path(info["weights_file"])
        assert wp.exists(), f"Missing R49 verifier weights: {wp}"
        actual_sha = sha256_file(wp)
        assert actual_sha == info["weights_sha256"], f"R49 verifier SHA mismatch: {k}"
        r49_verifiers[k] = {
            "dir": info["dir"],
            "weights_file": info["weights_file"],
            "weights_sha256": actual_sha,
        }

    r52_verifiers: Dict[str, Dict[str, str]] = {}
    for arm in ("armA_r52_ver2_vis_s52", "armB_r52_ver2_vis_s53"):
        rp = R52_RAW / f"stage1_qwen3_r52_{arm}_train_receipt.json"
        assert rp.exists(), f"Missing R52 receipt: {rp}"
        ckpt = json.loads(rp.read_text(encoding="utf-8"))["saved_checkpoints"]["step_500"]
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists(), f"Missing R52 verifier weights: {wp}"
        actual_sha = sha256_file(wp)
        assert actual_sha == ckpt["weights_sha256"], f"R52 verifier SHA mismatch: {arm}"
        r52_verifiers[arm] = {
            "dir": ckpt["dir"],
            "weights_file": ckpt["weights_file"],
            "weights_sha256": actual_sha,
        }

    cached_files: Dict[str, Dict[str, str]] = {}
    for k, info in r52_proto["r51_files"].items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached R51 SHA mismatch: {k}"
        cached_files[k] = info

    r52_ver_p = R52_RAW / "stage1_qwen3_r52_ver2_tta4.json"
    assert r52_ver_p.exists()
    cached_files["r52_ver2_tta4"] = {"path": str(r52_ver_p), "sha256": sha256_file(r52_ver_p)}

    template_files = {}
    for s, info in r52_proto["template_files"].items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Template SHA mismatch: {s}"
        template_files[s] = info

    proto = {
        "schema_version": "phase1_round53_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "nonet_params": {
            "tile_frac": 320.0 / 768.0,
            "cut_margin": 4.0,
            "max_tile_box_ratio": 0.85,
            "max_new_tokens": 384,
            "no_repeat_ngram_size": 24,
            "z_cluster_iou": 0.50,
            "u8_dedup_iou": 0.55,
        },
        "crop_params": {"out_size": 256, "context_scale": 2.5, "min_crop_side": 96.0},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "ref_agree_iou": 0.30, "p2_shift_iou": 0.78},
        "stage1_ckpts": stage1_ckpts,
        "r50_refiners": r50_refiners,
        "r49_verifiers": r49_verifiers,
        "r52_verifiers": r52_verifiers,
        "cached_files": cached_files,
        "template_files": template_files,
    }
    write_json(ART_DIR / "phase1_round53_frozen_protocol.json", proto)
    print("R53_PROTOCOL_OK", flush=True)


if __name__ == "__main__":
    main()
