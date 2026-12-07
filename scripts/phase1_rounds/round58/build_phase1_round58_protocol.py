"""Phase 1 Round 58 Protocol & High-Res 384x384 (144-Token) Recall-First Refiner v3 Builder (Zero GT Read)."""
from __future__ import annotations

import io
import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R50_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round50_protocol import _rot_box_ccw90_1000, _run_rot_unit_test  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R56_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round56-20261129\phase1_round56_frozen_protocol.json")
R57_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129\phase1_round57_frozen_protocol.json")
R57_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round58-20261129")

TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def render_refiner_crop_384(
    rgb: Image.Image,
    cand_bb: List[float],
    gt_bb: Optional[List[float]] = None,
    out_size: int = 384,
    context_scale: float = 2.5,
    min_crop_side: float = 96.0,
    rot_k: int = 0,
    rng: Optional[random.Random] = None,
    apply_photo_aug: bool = False,
) -> Tuple[Image.Image, Dict[str, Any], Optional[List[int]]]:
    w_img, h_img = rgb.width, rgb.height
    x1, y1, x2, y2 = [float(v) for v in cand_bb]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = min(float(max(w_img, h_img)), max(max(bw, bh) * context_scale, min_crop_side))
    half = 0.5 * side
    ix1, iy1, ix2, iy2 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    cw, ch = max(1, ix2 - ix1), max(1, iy2 - iy1)

    canvas = Image.new("RGB", (cw, ch), (32, 32, 32))
    vx1, vy1 = max(0, ix1), max(0, iy1)
    vx2, vy2 = min(w_img, ix2), min(h_img, iy2)
    if vx2 > vx1 and vy2 > vy1:
        canvas.paste(rgb.crop((vx1, vy1, vx2, vy2)), (vx1 - ix1, vy1 - iy1))

    resized = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)
    if apply_photo_aug and rng is not None and rng.random() < 0.75:
        resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.72, 1.30))
        resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.74, 1.30))
        resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.65, 1.35))
        resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.55, 1.40))
        arr = np.asarray(resized, dtype=np.float32)
        gains = np.array([rng.uniform(0.86, 1.14), rng.uniform(0.86, 1.14), rng.uniform(0.86, 1.14)], dtype=np.float32)
        resized = Image.fromarray(np.clip(arr * gains, 0.0, 255.0).astype(np.uint8))
        if rng.random() < 0.30:
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(58, 94))
            buf.seek(0)
            resized = Image.open(buf).convert("RGB")

    rx1 = max(1, min(out_size - 2, int(round((x1 - ix1) * out_size / float(cw)))))
    ry1 = max(1, min(out_size - 2, int(round((y1 - iy1) * out_size / float(ch)))))
    rx2 = max(rx1 + 2, min(out_size - 2, int(round((x2 - ix1) * out_size / float(cw)))))
    ry2 = max(ry1 + 2, min(out_size - 2, int(round((y2 - iy1) * out_size / float(ch)))))
    ImageDraw.Draw(resized).rectangle([rx1, ry1, rx2, ry2], outline=(255, 32, 32), width=3)

    gt_1000: Optional[List[int]] = None
    if gt_bb is not None:
        gx1, gy1, gx2, gy2 = [float(v) for v in gt_bb]
        nx1 = max(0, min(1000, int(round((gx1 - ix1) * 1000.0 / float(cw)))))
        ny1 = max(0, min(1000, int(round((gy1 - iy1) * 1000.0 / float(ch)))))
        nx2 = max(0, min(1000, int(round((gx2 - ix1) * 1000.0 / float(cw)))))
        ny2 = max(0, min(1000, int(round((gy2 - iy1) * 1000.0 / float(ch)))))
        gt_1000 = _rot_box_ccw90_1000([nx1, ny1, nx2, ny2], rot_k)

    for _ in range(rot_k % 4):
        resized = resized.transpose(Image.Transpose.ROTATE_90)

    meta = {"ix1": ix1, "iy1": iy1, "cw": cw, "ch": ch, "w_img": w_img, "h_img": h_img}
    return resized, meta, gt_1000


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _build_arm_dataset(
    seed: int,
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    six_tiles: Dict[str, Dict[str, Any]],
    emp_tiles: List[str],
    img_cache: Dict[str, Image.Image],
) -> Dict[str, int]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            bb = b["bbox_xyxy"]
            by_cls[b["label"]].append((tp, bb))
            if max(bb[2] - bb[0], bb[3] - bb[1]) < 40.0:
                by_cls[b["label"]].append((tp, bb))
    for cls_name in by_cls:
        rng.shuffle(by_cls[cls_name])

    pos_quotas = {"resistor": 420, "capacitor": 420, "ic": 140, "transistor": 110, "inductor": 100, "diode": 90}
    samples: List[Dict[str, Any]] = []

    for cls_name, quota in pos_quotas.items():
        pool = by_cls[cls_name]
        for i in range(quota):
            if i > 0 and i % len(pool) == 0:
                rng.shuffle(pool)
            tp, gt_bb = pool[i % len(pool)]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            hard = (i % 5 < 3)
            cand = list(gt_bb)
            for _ in range(36):
                if not hard:
                    dx1, dy1 = rng.uniform(-0.11, 0.11) * bw, rng.uniform(-0.11, 0.11) * bh
                    dx2, dy2 = rng.uniform(-0.11, 0.11) * bw, rng.uniform(-0.11, 0.11) * bh
                    trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.58:
                        cand = trial
                        break
                else:
                    sx = rng.uniform(-0.48, 0.48) * bw
                    sy = rng.uniform(-0.48, 0.48) * bh
                    scw = rng.uniform(0.65, 1.42)
                    sch = rng.uniform(0.65, 1.42)
                    cx, cy = 0.5 * (x1 + x2) + sx, 0.5 * (y1 + y2) + sy
                    trial = [
                        max(0.0, cx - 0.5 * bw * scw), max(0.0, cy - 0.5 * bh * sch),
                        min(768.0, cx + 0.5 * bw * scw), min(768.0, cy + 0.5 * bh * sch),
                    ]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.20 <= _iou(trial, gt_bb) <= 0.58:
                        cand = trial
                        break
            samples.append({"tile_path": tp, "cand_bb": cand, "gt_bb": gt_bb, "label": cls_name, "rot_k": rng.randint(0, 3)})

    six_list = list(six_tiles.values())

    # 200 pure background on six_tiles
    bg_cnt = 0
    while bg_cnt < 200:
        tinfo = six_list[rng.randrange(len(six_list))]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tinfo["boxes"]) < 0.05:
            samples.append({"tile_path": tinfo["tile_path"], "cand_bb": trial, "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})
            bg_cnt += 1

    # 120 empty-tile negatives
    for i in range(120):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "cand_bb": [x1, y1, x1 + bw, y1 + bh], "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})

    rng.shuffle(samples)
    assert len(samples) == 1600

    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop, _, gt_1000 = render_refiner_crop_384(
            img_cache[tp], s["cand_bb"], s["gt_bb"], out_size=384, context_scale=2.5,
            min_crop_side=96.0, rot_k=s["rot_k"], rng=rng, apply_photo_aug=True,
        )
        if s["label"] != "none":
            assert gt_1000 is not None
            if gt_1000[2] <= gt_1000[0]:
                gt_1000[2] = min(1000, gt_1000[0] + 2)
            if gt_1000[3] <= gt_1000[1]:
                gt_1000[3] = min(1000, gt_1000[1] + 2)
            target_text = json.dumps({"label": s["label"], "bbox_2d": gt_1000}, ensure_ascii=False)
        else:
            target_text = '{"label": "none"}'

        out_img = crops_dir / f"crop_{idx:04d}.png"
        crop.save(out_img, format="PNG")
        records.append({"idx": idx, "image_path": str(out_img), "label": s["label"], "target_text": target_text})

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    pos_cnt = sum(1 for r in records if r["label"] != "none")
    neg_cnt = sum(1 for r in records if r["label"] == "none")
    return {"total": len(records), "pos": pos_cnt, "neg": neg_cnt}


def main() -> None:
    _run_rot_unit_test()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    assert R22_SCHED.exists()
    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA, f"R22 SHA mismatch: {sched_sha}"
    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]

    six_tiles: Dict[str, Dict[str, Any]] = {}
    emp_tiles: List[str] = []
    train_boards = set()
    for st in steps:
        for ms in st["micro_steps"]:
            train_boards.add(ms["physical_board"])
            p = ms["tile_png_path"]
            if ms["category"] == "six" and p not in six_tiles:
                boxes = []
                for m in re.finditer(r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([a-z]+)"', ms["target_text"]):
                    x1, y1, x2, y2 = [int(v) * 768.0 / 1000.0 for v in m.groups()[:4]]
                    boxes.append({"label": m.group(5), "bbox_xyxy": [x1, y1, x2, y2]})
                six_tiles[p] = {"tile_path": p, "boxes": boxes}
            elif ms["category"] == "empty" and p not in emp_tiles:
                emp_tiles.append(p)

    eval_boards = set()
    for inp_p, key in (
        (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
        (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
    ):
        obj = json.loads(inp_p.read_text(encoding="utf-8"))
        for c in obj[key]:
            eval_boards.add(c["family"])
    assert len(train_boards & eval_boards) == 0, f"Board overlap: {train_boards & eval_boards}"

    img_cache: Dict[str, Image.Image] = {}
    s60_stats = _build_arm_dataset(60, CACHE_DIR / "crops_train_s60", CACHE_DIR / "crops_train_s60.json", six_tiles, emp_tiles, img_cache)
    s61_stats = _build_arm_dataset(61, CACHE_DIR / "crops_train_s61", CACHE_DIR / "crops_train_s61.json", six_tiles, emp_tiles, img_cache)

    r56_proto = json.loads(R56_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(r56_proto["cached_files"])
    r57_ver_p = R57_RAW / "stage1_qwen3_r57_ver384_tta4.json"
    assert r57_ver_p.exists()
    cached_files["r57_ver384_tta4"] = {"path": str(r57_ver_p), "sha256": sha256_file(r57_ver_p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    # Verify all 8 frozen verifier checkpoints (6 @256px from R56 + 2 @384px from R57)
    verifiers = dict(r56_proto["verifiers"])
    for r57_arm in ("armA_r57_ver384_vis_s58", "armB_r57_ver384_vis_s59"):
        rec_p = R57_RAW / f"stage1_qwen3_r57_{r57_arm}_train_receipt.json"
        assert rec_p.exists(), f"Missing R57 receipt: {rec_p}"
        ckpt = json.loads(rec_p.read_text(encoding="utf-8"))["saved_checkpoints"]["step_500"]
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"R57 ckpt SHA mismatch: {r57_arm}"
        verifiers[r57_arm] = ckpt

    # Build deduplicated union10 candidates (u8 + z_new)
    u8 = json.loads(pathlib.Path(cached_files["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(cached_files["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    u10_list = []
    seen = set()
    for c in u8 + zn:
        if c["key"] not in seen:
            seen.add(c["key"])
            u10_list.append(c)
    u10_p = CACHE_DIR / "r58_union10_candidates.json"
    write_json(u10_p, {"total": len(u10_list), "candidates": u10_list})

    proto = {
        "schema_version": "phase1_round58_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "crop_params": {"out_size": 384, "context_scale": 2.5, "min_crop_side": 96.0, "red_width": 3, "expected_visual_tokens": 144},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "wbf_iou": 0.55, "ref_agree_iou": 0.30, "p2_shift_iou": 0.78},
        "union10_candidates_file": str(u10_p),
        "union10_candidates_sha256": sha256_file(u10_p),
        "union10_count": len(u10_list),
        "arms": {
            "armA_r58_ref384_vis_s60": {
                "seed": 60, "manifest": str(CACHE_DIR / "crops_train_s60.json"), "stats": s60_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 3.0e-5, "min_lr": 3.0e-6, "warmup": 25,
            },
            "armB_r58_ref384_vis_s61": {
                "seed": 61, "manifest": str(CACHE_DIR / "crops_train_s61.json"), "stats": s61_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 3.0e-5, "min_lr": 3.0e-6, "warmup": 25,
            },
        },
        "verifiers": verifiers,
        "cached_files": cached_files,
        "template_files": r56_proto["template_files"],
    }
    write_json(ART_DIR / "phase1_round58_frozen_protocol.json", proto)
    print(f"R58_PROTOCOL_OK board_overlap=0 union10={len(u10_list)} verifiers={len(verifiers)} s60={s60_stats} s61={s61_stats}", flush=True)


if __name__ == "__main__":
    main()
