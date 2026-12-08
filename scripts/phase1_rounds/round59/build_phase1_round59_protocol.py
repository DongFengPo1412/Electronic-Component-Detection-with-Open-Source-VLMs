"""Phase 1 Round 59 Protocol: 8-View 4-Rot 384x384 Refiner TTA + R54->R58 Cascade Anchors (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R50_SCRIPTS, R58_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round50_protocol import _rot_box_ccw90_1000, _run_rot_unit_test  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R58_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round58-20261129\phase1_round58_frozen_protocol.json")
R58_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\raw")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round59-20261129")


def _run_r59_inverse_rot_unit_test() -> None:
    _run_rot_unit_test()
    b = [123, 234, 456, 789]
    for rot_k in range(4):
        rb = _rot_box_ccw90_1000(b, rot_k)
        ub = _rot_box_ccw90_1000(rb, (4 - rot_k) % 4)
        assert ub == b, f"Round-trip failed for rot_k={rot_k}: {ub} != {b}"

    img = Image.new("RGB", (768, 768), (20, 20, 20))
    gt_bb = [210.0, 315.0, 290.0, 375.0]
    ImageDraw.Draw(img).rectangle([210, 315, 290, 375], fill=(255, 255, 255))
    cand_bb = [200.0, 305.0, 300.0, 385.0]

    for rot_k in range(4):
        crop, meta, _ = render_refiner_crop_384(
            img, cand_bb, None, out_size=384, context_scale=2.5, min_crop_side=96.0, rot_k=rot_k, apply_photo_aug=False
        )
        arr = np.asarray(crop)
        mask = (arr[:, :, 0] > 230) & (arr[:, :, 1] > 230) & (arr[:, :, 2] > 230)
        ys, xs = np.where(mask)
        assert len(xs) > 0 and len(ys) > 0
        rx1 = int(round(xs.min() * 1000.0 / 384.0))
        ry1 = int(round(ys.min() * 1000.0 / 384.0))
        rx2 = int(round((xs.max() + 1) * 1000.0 / 384.0))
        ry2 = int(round((ys.max() + 1) * 1000.0 / 384.0))
        unrot = _rot_box_ccw90_1000([rx1, ry1, rx2, ry2], (4 - rot_k) % 4)
        rec = [
            meta["ix1"] + unrot[0] * meta["cw"] / 1000.0,
            meta["iy1"] + unrot[1] * meta["ch"] / 1000.0,
            meta["ix1"] + unrot[2] * meta["cw"] / 1000.0,
            meta["iy1"] + unrot[3] * meta["ch"] / 1000.0,
        ]
        errs = [abs(rec[i] - gt_bb[i]) for i in range(4)]
        assert max(errs) <= 3.0, f"PIL round-trip rot_k={rot_k} error {errs} > 3.0 px (rec={rec})"


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _fuse_pair(ba: Optional[List[float]], bb: Optional[List[float]], agree_iou: float) -> Optional[List[float]]:
    if ba is not None and bb is not None and _iou(ba, bb) >= agree_iou:
        return [round(0.5 * (ba[j] + bb[j]), 2) for j in range(4)]
    if bb is not None:
        return bb
    if ba is not None:
        return ba
    return None


def main() -> None:
    _run_r59_inverse_rot_unit_test()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    p58 = json.loads(R58_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(p58["cached_files"])

    armA = "armA_r58_ref384_vis_s60"
    armB = "armB_r58_ref384_vis_s61"
    refiners: Dict[str, Any] = {}
    for arm in (armA, armB):
        rec_p = R58_RAW / f"stage1_qwen3_r58_{arm}_train_receipt.json"
        assert rec_p.exists(), f"Missing R58 train receipt: {rec_p}"
        ckpt = json.loads(rec_p.read_text(encoding="utf-8"))["saved_checkpoints"]["step_400"]
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"R58 ckpt SHA mismatch: {arm}"
        refiners[arm] = ckpt

    r58_files = {
        "r58_armA_p1": R58_RAW / f"stage1_qwen3_r58_{armA}_p1_refined.json",
        "r58_armB_p1": R58_RAW / f"stage1_qwen3_r58_{armB}_p1_refined.json",
        "r58_armA_p2": R58_RAW / f"stage1_qwen3_r58_{armA}_p2_refined.json",
        "r58_armB_p2": R58_RAW / f"stage1_qwen3_r58_{armB}_p2_refined.json",
        "r58_ver8_tta4": R58_RAW / "stage1_qwen3_r58_ver8_tta4.json",
    }
    for k, p in r58_files.items():
        assert p.exists(), f"Missing R58 file: {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    u8 = json.loads(pathlib.Path(cached_files["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(cached_files["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u10_list = []
    seen = set()
    for src, lst in (("u8", u8), ("z", zn)):
        for c in lst:
            if c["key"] not in seen:
                seen.add(c["key"])
                cc = dict(c)
                cc["src"] = src
                u10_list.append(cc)

    r50_u8_p1a = json.loads(pathlib.Path(cached_files["r51_armA_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p1b = json.loads(pathlib.Path(cached_files["r51_armB_p1_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2a = json.loads(pathlib.Path(cached_files["r51_armA_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_u8_p2b = json.loads(pathlib.Path(cached_files["r51_armB_p2_refined"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1a = json.loads(pathlib.Path(cached_files["r53_armA_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p1b = json.loads(pathlib.Path(cached_files["r53_armB_z_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2a = json.loads(pathlib.Path(cached_files["r53_armA_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r50_z_p2b = json.loads(pathlib.Path(cached_files["r53_armB_z_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    r54_p1a = json.loads(pathlib.Path(cached_files["r54_armA_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p1b = json.loads(pathlib.Path(cached_files["r54_armB_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2a = json.loads(pathlib.Path(cached_files["r54_armA_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r54_p2b = json.loads(pathlib.Path(cached_files["r54_armB_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    r58_p1a = json.loads(pathlib.Path(cached_files["r58_armA_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r58_p1b = json.loads(pathlib.Path(cached_files["r58_armB_p1"]["path"]).read_text(encoding="utf-8"))["refined"]
    r58_p2a = json.loads(pathlib.Path(cached_files["r58_armA_p2"]["path"]).read_text(encoding="utf-8"))["refined"]
    r58_p2b = json.loads(pathlib.Path(cached_files["r58_armB_p2"]["path"]).read_text(encoding="utf-8"))["refined"]

    agree_iou = float(p58["nms_params"]["ref_agree_iou"])
    p2_shift_iou = float(p58["nms_params"]["p2_shift_iou"])

    anchors = []
    n_r58_any = 0
    n_cascade = 0
    crop_tasks = 0

    for c in u10_list:
        k, sname, cid, src = c["key"], c["suite"], c["case_id"], c["src"]
        if src == "u8":
            r50_1 = _fuse_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = _fuse_pair(r50_u8_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_u8_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], agree_iou) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou) else None
        else:
            r50_1 = _fuse_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], agree_iou)
            r50_2 = _fuse_pair(r50_z_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_z_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], agree_iou) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < p2_shift_iou) else None
        b50 = r50_2 if r50_2 is not None else r50_1

        r54_1 = _fuse_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], agree_iou)
        r54_2 = _fuse_pair(r54_p2a[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], r54_p2b[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], agree_iou) if (r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < p2_shift_iou) else None
        b54 = r54_2 if r54_2 is not None else r54_1

        p1a_bb, p1b_bb = r58_p1a[k]["refined_bbox_xyxy"], r58_p1b[k]["refined_bbox_xyxy"]
        r58_1 = _fuse_pair(p1a_bb, p1b_bb, agree_iou)
        r58_2 = None
        p2a_bb, p2b_bb = None, None
        if r58_1 is not None and _iou(c["bbox_xyxy"], r58_1) < p2_shift_iou:
            rk1 = _box_key(sname, cid, r58_1)
            p2a_bb = r58_p2a[rk1]["refined_bbox_xyxy"]
            p2b_bb = r58_p2b[rk1]["refined_bbox_xyxy"]
            r58_2 = _fuse_pair(p2a_bb, p2b_bb, agree_iou)
        b58 = r58_2 if r58_2 is not None else r58_1

        if b58 is not None:
            n_r58_any += 1
            raw_r0 = [p2a_bb, p2b_bb] if r58_2 is not None else [p1a_bb, p1b_bb]
            rot0_boxes = [bb for bb in raw_r0 if bb is not None]
            rots = [1, 2, 3]
            anchors.append({
                "key": k, "suite": sname, "case_id": cid, "src": src, "kind": "r58_any",
                "anchor_bb": b58, "rots_to_run": rots, "rot0_boxes": rot0_boxes,
                "b50": b50, "b54": b54, "b58": b58,
            })
            crop_tasks += len(rots)
        elif b54 is not None or b50 is not None:
            n_cascade += 1
            rots = [0, 1, 2, 3]
            anchors.append({
                "key": k, "suite": sname, "case_id": cid, "src": src, "kind": "cascade_256",
                "anchor_bb": b54 if b54 is not None else b50, "rots_to_run": rots, "rot0_boxes": [],
                "b50": b50, "b54": b54, "b58": None,
            })
            crop_tasks += len(rots)

    assert len(anchors) == 718, f"Expected 718 active anchors, got {len(anchors)}"
    assert n_r58_any == 555 and n_cascade == 163
    assert crop_tasks == 2317

    anchors_p = CACHE_DIR / "r59_active_anchors.json"
    write_json(anchors_p, {"active_total": len(anchors), "r58_any": n_r58_any, "cascade_256": n_cascade, "crop_tasks_per_arm": crop_tasks, "anchors": anchors})

    proto = {
        "schema_version": "phase1_round59_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "crop_params": p58["crop_params"],
        "nms_params": p58["nms_params"],
        "active_anchors_file": str(anchors_p),
        "active_anchors_sha256": sha256_file(anchors_p),
        "active_counts": {"active_total": len(anchors), "r58_any": n_r58_any, "cascade_256": n_cascade, "crop_tasks_per_arm": crop_tasks},
        "refiners_r58": refiners,
        "verifiers": p58["verifiers"],
        "cached_files": cached_files,
        "template_files": p58["template_files"],
    }
    write_json(ART_DIR / "phase1_round59_frozen_protocol.json", proto)
    print(f"R59_PROTOCOL_OK active_total={len(anchors)} r58_any={n_r58_any} cascade_256={n_cascade} crop_tasks_per_arm={crop_tasks}", flush=True)


if __name__ == "__main__":
    main()
