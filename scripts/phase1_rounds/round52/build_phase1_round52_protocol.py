"""Phase 1 Round 52 Protocol & Domain-Augmented 2,000-Crop Builder (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageEnhance

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R45_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw")
R51_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129")
R51_RAW = R51_CACHE / "raw"

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round52-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round52-20261129")

CLS_TO_LETTER = {
    "capacitor": "A",
    "resistor": "B",
    "inductor": "C",
    "transistor": "D",
    "diode": "E",
    "ic": "F",
    "none": "N",
}
TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def render_redbox_crop_aug(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 256,
    context_scale: float = 2.5,
    min_crop_side: float = 96.0,
    rot_k: int = 0,
    rng: Optional[random.Random] = None,
    apply_photo_aug: bool = False,
) -> Image.Image:
    w_img, h_img = rgb.width, rgb.height
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = min(float(max(w_img, h_img)), max(max(bw, bh) * context_scale, min_crop_side))
    half = 0.5 * side
    sx1, sy1, sx2, sy2 = cx - half, cy - half, cx + half, cy + half

    ix1, iy1, ix2, iy2 = int(round(sx1)), int(round(sy1)), int(round(sx2)), int(round(sy2))
    cw, ch = max(1, ix2 - ix1), max(1, iy2 - iy1)
    canvas = Image.new("RGB", (cw, ch), (32, 32, 32))

    vx1, vy1 = max(0, ix1), max(0, iy1)
    vx2, vy2 = min(w_img, ix2), min(h_img, iy2)
    if vx2 > vx1 and vy2 > vy1:
        patch = rgb.crop((vx1, vy1, vx2, vy2))
        canvas.paste(patch, (vx1 - ix1, vy1 - iy1))

    resized = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)
    if apply_photo_aug and rng is not None and rng.random() < 0.75:
        resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.72, 1.28))
        resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.75, 1.30))
        resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.65, 1.35))
        resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.75, 1.35))

    rx1 = max(1, min(out_size - 2, int(round((x1 - ix1) * out_size / float(cw)))))
    ry1 = max(1, min(out_size - 2, int(round((y1 - iy1) * out_size / float(ch)))))
    rx2 = max(rx1 + 2, min(out_size - 2, int(round((x2 - ix1) * out_size / float(cw)))))
    ry2 = max(ry1 + 2, min(out_size - 2, int(round((y2 - iy1) * out_size / float(ch)))))

    draw = ImageDraw.Draw(resized)
    draw.rectangle([rx1, ry1, rx2, ry2], outline=(255, 32, 32), width=2)

    if rot_k % 4 == 1:
        resized = resized.transpose(Image.Transpose.ROTATE_90)
    elif rot_k % 4 == 2:
        resized = resized.transpose(Image.Transpose.ROTATE_180)
    elif rot_k % 4 == 3:
        resized = resized.transpose(Image.Transpose.ROTATE_270)
    return resized


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _build_crops_for_seed(
    seed: int,
    six_tiles: Dict[str, Dict[str, Any]],
    emp_tiles: List[str],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
) -> Dict[str, int]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            by_cls[b["label"]].append((tp, b["bbox_xyxy"]))
    for cls_name in by_cls:
        rng.shuffle(by_cls[cls_name])

    pos_quotas = {"resistor": 340, "capacitor": 340, "ic": 110, "transistor": 80, "inductor": 70, "diode": 60}
    samples: List[Dict[str, Any]] = []

    for cls_name, quota in pos_quotas.items():
        pool = by_cls[cls_name]
        for i in range(quota):
            if i > 0 and i % len(pool) == 0:
                rng.shuffle(pool)
            tp, gt_bb = pool[i % len(pool)]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            cand = list(gt_bb)
            for _ in range(16):
                dx1 = rng.uniform(-0.09, 0.09) * bw
                dy1 = rng.uniform(-0.09, 0.09) * bh
                dx2 = rng.uniform(-0.09, 0.09) * bw
                dy2 = rng.uniform(-0.09, 0.09) * bh
                trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.65:
                    cand = trial
                    break
            samples.append({
                "tile_path": tp, "bbox_xyxy": cand, "label": cls_name,
                "letter": CLS_TO_LETTER[cls_name], "kind": "pos", "rot_k": rng.randint(0, 3),
            })

    six_list = list(six_tiles.values())

    # 400 Hard Near-Misses (0.20 <= max_iou <= 0.45)
    nm_cnt = 0
    attempts = 0
    while nm_cnt < 400 and attempts < 40000:
        attempts += 1
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        x1, y1, x2, y2 = gt_bb
        bw, bh = x2 - x1, y2 - y1
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.90) * bw
        sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.90) * bh
        sc = rng.uniform(0.65, 1.45)
        nw, nh = max(6.0, bw * sc), max(6.0, bh * sc)
        trial = [
            max(0.0, cx + sx - 0.5 * nw), max(0.0, cy + sy - 0.5 * nh),
            min(768.0, cx + sx + 0.5 * nw), min(768.0, cy + sy + 0.5 * nh),
        ]
        if trial[2] - trial[0] < 6.0 or trial[3] - trial[1] < 6.0:
            continue
        mi = _max_iou(trial, tile["boxes"])
        if 0.20 <= mi <= 0.45:
            samples.append({
                "tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none",
                "letter": "N", "kind": "neg_nearmiss", "rot_k": rng.randint(0, 3),
            })
            nm_cnt += 1
    assert nm_cnt == 400, f"Only generated {nm_cnt} near-miss negatives"

    # 300 Pure Background on six_tiles (max_iou < 0.05)
    bg_cnt = 0
    attempts = 0
    while bg_cnt < 300 and attempts < 30000:
        attempts += 1
        tile = rng.choice(six_list)
        w = rng.uniform(16.0, 120.0)
        h = rng.uniform(16.0, 120.0)
        x1 = rng.uniform(0.0, 768.0 - w)
        y1 = rng.uniform(0.0, 768.0 - h)
        trial = [x1, y1, x1 + w, y1 + h]
        if _max_iou(trial, tile["boxes"]) < 0.05:
            samples.append({
                "tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none",
                "letter": "N", "kind": "neg_bg", "rot_k": rng.randint(0, 3),
            })
            bg_cnt += 1
    assert bg_cnt == 300

    # 150 Empty-Tile Negatives
    for i in range(150):
        tp = emp_tiles[i % len(emp_tiles)]
        w = rng.uniform(16.0, 120.0)
        h = rng.uniform(16.0, 120.0)
        x1 = rng.uniform(0.0, 768.0 - w)
        y1 = rng.uniform(0.0, 768.0 - h)
        samples.append({
            "tile_path": tp, "bbox_xyxy": [x1, y1, x1 + w, y1 + h], "label": "none",
            "letter": "N", "kind": "neg_empty", "rot_k": rng.randint(0, 3),
        })

    # 150 Oversized / Merged Multi-Component Negatives (0.10 <= max_iou <= 0.42)
    ov_cnt = 0
    attempts = 0
    while ov_cnt < 150 and attempts < 20000:
        attempts += 1
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        x1, y1, x2, y2 = gt_bb
        bw, bh = x2 - x1, y2 - y1
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        sc = rng.uniform(1.8, 3.0)
        nw, nh = min(300.0, bw * sc), min(300.0, bh * sc)
        dx, dy = rng.uniform(-0.25, 0.25) * nw, rng.uniform(-0.25, 0.25) * nh
        trial = [
            max(0.0, cx + dx - 0.5 * nw), max(0.0, cy + dy - 0.5 * nh),
            min(768.0, cx + dx + 0.5 * nw), min(768.0, cy + dy + 0.5 * nh),
        ]
        if trial[2] - trial[0] < 12.0 or trial[3] - trial[1] < 12.0:
            continue
        mi = _max_iou(trial, tile["boxes"])
        if 0.10 <= mi <= 0.42:
            samples.append({
                "tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none",
                "letter": "N", "kind": "neg_oversized", "rot_k": rng.randint(0, 3),
            })
            ov_cnt += 1
    assert ov_cnt == 150, f"Only generated {ov_cnt} oversized negatives"

    rng.shuffle(samples)
    assert len(samples) == 2000

    img_cache: Dict[str, Image.Image] = {}
    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop = render_redbox_crop_aug(
            img_cache[tp], s["bbox_xyxy"], out_size=256, context_scale=2.5,
            min_crop_side=96.0, rot_k=s["rot_k"], rng=rng, apply_photo_aug=True,
        )
        cp = crops_dir / f"crop_{idx:04d}.png"
        crop.save(str(cp), format="PNG")
        records.append({
            "idx": idx, "crop_path": str(cp), "label": s["label"],
            "letter": s["letter"], "kind": s["kind"], "rot_k": s["rot_k"],
        })

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    pos_n = sum(1 for r in records if r["letter"] != "N")
    neg_n = len(records) - pos_n
    return {"total": len(records), "pos": pos_n, "neg": neg_n}


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA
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
    for p, key in (
        (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
        (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
    ):
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            eval_boards.add(c["family"])
    assert len(train_boards & eval_boards) == 0, f"Board leakage: {train_boards & eval_boards}"

    stats_s52 = _build_crops_for_seed(52, six_tiles, emp_tiles, CACHE_DIR / "crops_train_s52", CACHE_DIR / "crops_train_s52.json")
    stats_s53 = _build_crops_for_seed(53, six_tiles, emp_tiles, CACHE_DIR / "crops_train_s53", CACHE_DIR / "crops_train_s53.json")

    r51_files = {
        "r51_union8_candidates": R51_CACHE / "r51_union8_candidates.json",
        "r51_armA_p1_refined": R51_RAW / "stage1_qwen3_r51_armA_r50_refiner_vis_s50_p1_refined.json",
        "r51_armB_p1_refined": R51_RAW / "stage1_qwen3_r51_armB_r50_refiner_vis_s51_p1_refined.json",
        "r51_armA_p2_refined": R51_RAW / "stage1_qwen3_r51_armA_r50_refiner_vis_s50_p2_refined.json",
        "r51_armB_p2_refined": R51_RAW / "stage1_qwen3_r51_armB_r50_refiner_vis_s51_p2_refined.json",
        "r51_r49ver_on_orig": R51_RAW / "stage1_qwen3_r51_r49ver_on_orig.json",
        "r51_r49ver_tta4": R51_RAW / "stage1_qwen3_r51_r49ver_tta4.json",
    }
    r51_locked = {}
    for k, p in r51_files.items():
        assert p.exists(), f"Missing R51 file: {p}"
        r51_locked[k] = {"path": str(p), "sha256": sha256_file(p)}

    template_files = {}
    for s in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
        tp = R45_RAW / f"stage1_qwen3_r45_ms6_ce_cons2_{s}.jsonl"
        assert tp.exists(), f"Missing template: {tp}"
        template_files[s] = {"path": str(tp), "sha256": sha256_file(tp)}

    proto = {
        "schema_version": "phase1_round52_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "crop_params": {"out_size": 256, "context_scale": 2.5, "min_crop_side": 96.0},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "ref_agree_iou": 0.30, "p2_shift_iou": 0.78},
        "arms": {
            "armA_r52_ver2_vis_s52": {
                "seed": 52, "manifest": str(CACHE_DIR / "crops_train_s52.json"), "stats": stats_s52,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
            "armB_r52_ver2_vis_s53": {
                "seed": 53, "manifest": str(CACHE_DIR / "crops_train_s53.json"), "stats": stats_s53,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
        },
        "r51_files": r51_locked,
        "template_files": template_files,
    }
    write_json(ART_DIR / "phase1_round52_frozen_protocol.json", proto)
    print(f"R52_PROTOCOL_OK board_overlap=0 s52={stats_s52} s53={stats_s53}", flush=True)


if __name__ == "__main__":
    main()
