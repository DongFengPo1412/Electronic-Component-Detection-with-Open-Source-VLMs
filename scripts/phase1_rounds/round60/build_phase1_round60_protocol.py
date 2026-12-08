"""Phase 1 Round 60 Protocol: Stage-1 Multi-Orientation 90/180-deg Expansion + Unit Test (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
for _p in (R12_SCRIPTS, R50_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round50_protocol import _run_rot_unit_test  # noqa: E402

R53_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round53-20261129\phase1_round53_frozen_protocol.json")
R59_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round59-20261129\phase1_round59_frozen_protocol.json")
R59_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129")


def inv_rot_stage1_768(bb: List[float], rot_k: int) -> List[float]:
    bx1, by1, bx2, by2 = [float(v) for v in bb]
    rk = rot_k % 4
    if rk == 0:
        return [bx1, by1, bx2, by2]
    if rk == 1:
        return [768.0 - by2, bx1, 768.0 - by1, bx2]
    if rk == 2:
        return [768.0 - bx2, 768.0 - by2, 768.0 - bx1, 768.0 - by1]
    return [by1, 768.0 - bx2, by2, 768.0 - bx1]


def _run_stage1_pil_inverse_rot_test() -> None:
    _run_rot_unit_test()
    img = Image.new("RGB", (768, 768), (16, 16, 16))
    cases = [
        ([0, 0, 768, 768], [115.0, 220.0, 175.0, 255.0]),
        ([0, 0, 416, 416], [115.0, 220.0, 175.0, 255.0]),
        ([352, 352, 768, 768], [510.0, 560.0, 590.0, 610.0]),
    ]
    for win, gt_bb in cases:
        im_w = img.copy()
        ImageDraw.Draw(im_w).rectangle([int(gt_bb[0]), int(gt_bb[1]), int(gt_bb[2]) - 1, int(gt_bb[3]) - 1], fill=(255, 255, 255))
        wx1, wy1, wx2, wy2 = win
        tw, th = float(wx2 - wx1), float(wy2 - wy1)
        crop = im_w.crop((wx1, wy1, wx2, wy2)).resize((768, 768), Image.Resampling.BICUBIC)
        for rot_k in (1, 2):
            c_rot = crop
            for _ in range(rot_k):
                c_rot = c_rot.transpose(Image.Transpose.ROTATE_90)
            arr = np.asarray(c_rot)
            mask = (arr[:, :, 0] > 200) & (arr[:, :, 1] > 200) & (arr[:, :, 2] > 200)
            ys, xs = np.where(mask)
            assert len(xs) > 0 and len(ys) > 0
            bx1, by1, bx2, by2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            ux1, uy1, ux2, uy2 = inv_rot_stage1_768([bx1, by1, bx2, by2], rot_k)
            rec = [wx1 + ux1 * tw / 768.0, wy1 + uy1 * th / 768.0, wx1 + ux2 * tw / 768.0, wy1 + uy2 * th / 768.0]
            errs = [abs(rec[i] - gt_bb[i]) for i in range(4)]
            assert max(errs) <= 2.5, f"Stage-1 PIL rot_k={rot_k} win={win} err={errs} > 2.5 (rec={rec})"


def main() -> None:
    _run_stage1_pil_inverse_rot_test()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    p53 = json.loads(R53_PROTO.read_text(encoding="utf-8"))
    p59 = json.loads(R59_PROTO.read_text(encoding="utf-8"))

    stage1_ckpts = dict(p53["stage1_ckpts"])
    for k, ckpt in stage1_ckpts.items():
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"Stage1 ckpt SHA mismatch: {k}"

    for k, ckpt in p59["refiners_r58"].items():
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"Refiner ckpt SHA mismatch: {k}"

    for k, ckpt in p59["verifiers"].items():
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"Verifier ckpt SHA mismatch: {k}"

    cached_files = dict(p59["cached_files"])
    for k, p in (
        ("r59_tta8_consensus", R59_RAW / "stage1_qwen3_r59_tta8_consensus.json"),
        ("r59_ver8_tta4", R59_RAW / "stage1_qwen3_r59_ver8_tta4.json"),
    ):
        assert p.exists(), f"Missing R59 file: {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    proto = {
        "schema_version": "phase1_round60_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "rot_stage1_params": {
            "rots": [1, 2],
            "quad_frac": 416.0 / 768.0,
            "cut_margin": 4.0,
            "max_tile_box_ratio": 0.85,
            "max_new_tokens": 512,
            "no_repeat_ngram_size": 24,
            "dedup_iou": 0.55,
        },
        "crop_params": p59["crop_params"],
        "nms_params": p59["nms_params"],
        "stage1_ckpts": stage1_ckpts,
        "refiners_r58": p59["refiners_r58"],
        "verifiers": p59["verifiers"],
        "active_anchors_file": p59["active_anchors_file"],
        "active_anchors_sha256": p59["active_anchors_sha256"],
        "cached_files": cached_files,
        "template_files": p59["template_files"],
    }
    write_json(ART_DIR / "phase1_round60_frozen_protocol.json", proto)
    print(f"R60_PROTOCOL_OK stage1={list(stage1_ckpts.keys())} refiners={len(p59['refiners_r58'])} verifiers={len(p59['verifiers'])}", flush=True)


if __name__ == "__main__":
    main()
