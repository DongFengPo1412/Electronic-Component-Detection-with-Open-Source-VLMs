"""Phase 1 Round 49 Protocol & Crop Dataset Builder: Pure-VLM Stage-2 Red-Box Crop Verifier."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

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
R43_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw")
R44_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw")
R45_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129")
CROPS_DIR = CACHE_DIR / "crops_train"
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round49-20261129")

CLS_TO_LETTER = {
    "capacitor": "A",
    "resistor": "B",
    "inductor": "C",
    "transistor": "D",
    "diode": "E",
    "ic": "F",
    "none": "N",
}


def render_redbox_crop(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 256,
    context_scale: float = 2.5,
    min_crop_side: float = 96.0,
    rot_k: int = 0,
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


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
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

    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            by_cls[b["label"]].append((tp, b["bbox_xyxy"]))

    rng = random.Random(49)
    pos_quotas = {"capacitor": 200, "resistor": 200, "ic": 80, "transistor": 48, "inductor": 40, "diode": 32}
    samples: List[Dict[str, Any]] = []

    for cls_name, quota in pos_quotas.items():
        pool = by_cls[cls_name]
        for i in range(quota):
            tp, gt_bb = pool[i % len(pool)]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            cand = list(gt_bb)
            for _ in range(12):
                dx1 = rng.uniform(-0.08, 0.08) * bw
                dy1 = rng.uniform(-0.08, 0.08) * bh
                dx2 = rng.uniform(-0.08, 0.08) * bw
                dy2 = rng.uniform(-0.08, 0.08) * bh
                trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.65:
                    cand = trial
                    break
            samples.append({"tile_path": tp, "bbox_xyxy": cand, "label": cls_name, "letter": CLS_TO_LETTER[cls_name], "kind": "pos", "rot_k": rng.randint(0, 3)})

    six_list = list(six_tiles.values())
    # 240 pure background on six_class tiles
    bg_cnt = 0
    while bg_cnt < 240:
        tinfo = six_list[rng.randrange(len(six_list))]
        bw = rng.uniform(22.0, 110.0)
        bh = rng.uniform(22.0, 110.0)
        x1 = rng.uniform(8.0, 760.0 - bw)
        y1 = rng.uniform(8.0, 760.0 - bh)
        cand = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(cand, tinfo["boxes"]) < 0.05:
            samples.append({"tile_path": tinfo["tile_path"], "bbox_xyxy": cand, "label": "none", "letter": "N", "kind": "neg_bg", "rot_k": rng.randint(0, 3)})
            bg_cnt += 1

    # 120 empty-tile negatives
    for i in range(120):
        tp = emp_tiles[i % len(emp_tiles)]
        bw = rng.uniform(22.0, 120.0)
        bh = rng.uniform(22.0, 120.0)
        x1 = rng.uniform(8.0, 760.0 - bw)
        y1 = rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "bbox_xyxy": [x1, y1, x1 + bw, y1 + bh], "label": "none", "letter": "N", "kind": "neg_empty", "rot_k": rng.randint(0, 3)})

    # 240 hard shifted/oversized negatives (0.05 <= max_iou <= 0.35)
    all_gt_flat = [(tp, b["bbox_xyxy"]) for tp, info in six_tiles.items() for b in info["boxes"]]
    hard_cnt = 0
    while hard_cnt < 240:
        tp, gt_bb = all_gt_flat[rng.randrange(len(all_gt_flat))]
        x1, y1, x2, y2 = gt_bb
        bw, bh = x2 - x1, y2 - y1
        if rng.random() < 0.65:
            sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85) * bw
            sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85) * bh
            trial = [max(0.0, x1 + sx), max(0.0, y1 + sy), min(768.0, x2 + sx), min(768.0, y2 + sy)]
        else:
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            sc = rng.uniform(2.0, 3.0)
            trial = [max(0.0, cx - 0.5 * bw * sc), max(0.0, cy - 0.5 * bh * sc), min(768.0, cx + 0.5 * bw * sc), min(768.0, cy + 0.5 * bh * sc)]
        if trial[2] - trial[0] >= 8.0 and trial[3] - trial[1] >= 8.0:
            mi = _max_iou(trial, six_tiles[tp]["boxes"])
            if 0.05 <= mi <= 0.35:
                samples.append({"tile_path": tp, "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "neg_hard", "rot_k": rng.randint(0, 3)})
                hard_cnt += 1

    rng.shuffle(samples)
    assert len(samples) == 1200

    img_cache: Dict[str, Image.Image] = {}
    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop = render_redbox_crop(img_cache[tp], s["bbox_xyxy"], out_size=256, context_scale=2.5, min_crop_side=96.0, rot_k=s["rot_k"])
        crop_p = CROPS_DIR / f"crop_{idx:04d}.png"
        crop.save(crop_p)
        records.append({"idx": idx, "crop_path": str(crop_p), "label": s["label"], "letter": s["letter"], "kind": s["kind"]})

    write_json(CACHE_DIR / "crops_train_1200.json", {"records": records})

    stage1_files = {}
    for suite in ("fics_dev6", "nat6"):
        p = R43_RAW / f"stage1_qwen3_r43_ens4_tok768_cons2_{suite}.jsonl"
        assert p.exists()
        stage1_files[f"r43_ens4_tok768_cons2_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}
    for suite in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
        p44 = R44_RAW / f"stage1_qwen3_r44_ens3_ce_tok768_cons2_{suite}.jsonl"
        assert p44.exists()
        stage1_files[f"r44_ens3_ce_tok768_cons2_{suite}"] = {"path": str(p44), "sha256": sha256_file(p44)}
        for m in ("ens3_quad448_cons2", "ms6_ce_cons2", "ms_scale_router"):
            pm = R45_RAW / f"stage1_qwen3_r45_{m}_{suite}.jsonl"
            assert pm.exists()
            stage1_files[f"r45_{m}_{suite}"] = {"path": str(pm), "sha256": sha256_file(pm)}

    proto_obj = {
        "schema_version": "phase1_round49_frozen_protocol_v1",
        "unmerged_peft": True,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "train_crops_manifest": str(CACHE_DIR / "crops_train_1200.json"),
        "train_crops_count": len(records),
        "crop_params": {"out_size": 256, "context_scale": 2.5, "min_crop_side": 96.0},
        "arms": {
            "armA_r49_cropver_llm": {
                "target_modules": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
                "expected_vis_modules": 0,
                "seed": 49, "grad_accum": 4, "peak_lr": 3.0e-5, "min_lr": 3.0e-6, "warmup": 15,
            },
            "armB_r49_cropver_vis_llm": {
                "target_modules": r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$",
                "expected_vis_modules": 104,
                "seed": 49, "grad_accum": 4, "peak_lr": 3.0e-5, "min_lr": 3.0e-6, "warmup": 15,
            },
        },
        "stage1_files": stage1_files,
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65},
    }
    write_json(ART_DIR / "phase1_round49_frozen_protocol.json", proto_obj)
    print(f"R49_PROTOCOL_OK train_crops=1200 pos=600 neg=600 stage1_files={len(stage1_files)}")


if __name__ == "__main__":
    main()
