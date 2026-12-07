"""Phase 1 Round 57 Protocol & 384x384 (144-Token) Verifier v4 Dataset Builder (Zero GT Read)."""
from __future__ import annotations

import io
import json
import pathlib
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R56_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round56-20261129\phase1_round56_frozen_protocol.json")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129")

CLS_TO_LETTER = {
    "capacitor": "A", "resistor": "B", "inductor": "C",
    "transistor": "D", "diode": "E", "ic": "F", "none": "N",
}
TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)
AGREE_IOU = 0.30
P2_SHIFT_IOU = 0.78


def render_redbox_crop_384(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 384,
    context_scale: float = 2.5,
    min_crop_side: float = 96.0,
    rot_k: int = 0,
    rng: Optional[random.Random] = None,
    apply_aug: bool = False,
) -> Image.Image:
    w_img, h_img = rgb.width, rgb.height
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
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
    if apply_aug and rng is not None and rng.random() < 0.75:
        resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.72, 1.30))
        resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.74, 1.30))
        resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.65, 1.35))
        resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.55, 1.40))
        arr = np.asarray(resized, dtype=np.float32)
        gains = np.array([rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12)], dtype=np.float32)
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

    for _ in range(rot_k % 4):
        resized = resized.transpose(Image.Transpose.ROTATE_90)
    return resized


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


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


def _build_crops_for_seed(
    seed: int,
    six_tiles: Dict[str, Dict[str, Any]],
    emp_tiles: List[str],
    mined: Dict[str, Any],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    img_cache: Dict[str, Image.Image],
) -> Dict[str, int]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    six_list = list(six_tiles.values())

    samples: List[Dict[str, Any]] = []
    mp_pool = list(mined["mined_pos"])
    rng.shuffle(mp_pool)
    used_mp = mp_pool[: min(150, len(mp_pool))]
    for x in used_mp:
        samples.append({**x, "rot_k": rng.randint(0, 3)})

    rem_pos = 1000 - len(used_mp)
    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            bb = b["bbox_xyxy"]
            by_cls[b["label"]].append((tp, bb))
            if max(bb[2] - bb[0], bb[3] - bb[1]) < 36.0:
                by_cls[b["label"]].append((tp, bb))
    for cn in by_cls:
        rng.shuffle(by_cls[cn])

    weights = [("resistor", 0.34), ("capacitor", 0.34), ("ic", 0.11), ("transistor", 0.08), ("inductor", 0.07), ("diode", 0.06)]
    quotas = {cn: int(round(rem_pos * w)) for cn, w in weights}
    quotas["resistor"] += rem_pos - sum(quotas.values())

    for cls_name, q in quotas.items():
        pool = by_cls[cls_name]
        for i in range(q):
            if i > 0 and i % len(pool) == 0:
                rng.shuffle(pool)
            tp, gt_bb = pool[i % len(pool)]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            cand = list(gt_bb)
            for _ in range(16):
                dx1, dy1 = rng.uniform(-0.09, 0.09) * bw, rng.uniform(-0.09, 0.09) * bh
                dx2, dy2 = rng.uniform(-0.09, 0.09) * bw, rng.uniform(-0.09, 0.09) * bh
                trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.65:
                    cand = trial
                    break
            samples.append({"tile_path": tp, "bbox_xyxy": cand, "label": cls_name, "letter": CLS_TO_LETTER[cls_name], "kind": "gt_pos", "rot_k": rng.randint(0, 3)})

    mnm_pool = list(mined["mined_hard_nm"])
    mbg_pool = list(mined["mined_hard_bg"])
    rng.shuffle(mnm_pool)
    rng.shuffle(mbg_pool)
    used_mnm = mnm_pool[: min(150, len(mnm_pool))]
    used_mbg = mbg_pool[: min(150, len(mbg_pool))]
    for x in used_mnm + used_mbg:
        samples.append({**x, "rot_k": rng.randint(0, 3)})

    rem_neg = 1000 - len(used_mnm) - len(used_mbg)
    n_syn_nm = int(round(rem_neg * 0.45))
    n_syn_ov = int(round(rem_neg * 0.20))
    n_syn_bg = int(round(rem_neg * 0.20))
    n_syn_emp = rem_neg - n_syn_nm - n_syn_ov - n_syn_bg

    cnt = 0
    while cnt < n_syn_nm:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.90) * bw
        sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.90) * bh
        sc = rng.uniform(0.65, 1.45)
        nw, nh = max(6.0, bw * sc), max(6.0, bh * sc)
        trial = [max(0.0, cx + sx - 0.5 * nw), max(0.0, cy + sy - 0.5 * nh), min(768.0, cx + sx + 0.5 * nw), min(768.0, cy + sy + 0.5 * nh)]
        if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.20 <= _max_iou(trial, tile["boxes"]) <= 0.45:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_nm", "rot_k": rng.randint(0, 3)})
            cnt += 1

    cnt = 0
    while cnt < n_syn_ov:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        sc = rng.uniform(1.8, 3.0)
        nw, nh = min(300.0, bw * sc), min(300.0, bh * sc)
        dx, dy = rng.uniform(-0.25, 0.25) * nw, rng.uniform(-0.25, 0.25) * nh
        trial = [max(0.0, cx + dx - 0.5 * nw), max(0.0, cy + dy - 0.5 * nh), min(768.0, cx + dx + 0.5 * nw), min(768.0, cy + dy + 0.5 * nh)]
        if trial[2] - trial[0] >= 12.0 and trial[3] - trial[1] >= 12.0 and 0.10 <= _max_iou(trial, tile["boxes"]) <= 0.42:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_ov", "rot_k": rng.randint(0, 3)})
            cnt += 1

    cnt = 0
    while cnt < n_syn_bg:
        tile = rng.choice(six_list)
        w, h = rng.uniform(16.0, 120.0), rng.uniform(16.0, 120.0)
        x1, y1 = rng.uniform(0.0, 768.0 - w), rng.uniform(0.0, 768.0 - h)
        trial = [x1, y1, x1 + w, y1 + h]
        if _max_iou(trial, tile["boxes"]) < 0.05:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_bg", "rot_k": rng.randint(0, 3)})
            cnt += 1

    for i in range(n_syn_emp):
        tp = emp_tiles[i % len(emp_tiles)]
        w, h = rng.uniform(16.0, 120.0), rng.uniform(16.0, 120.0)
        x1, y1 = rng.uniform(0.0, 768.0 - w), rng.uniform(0.0, 768.0 - h)
        samples.append({"tile_path": tp, "bbox_xyxy": [x1, y1, x1 + w, y1 + h], "label": "none", "letter": "N", "kind": "syn_emp", "rot_k": rng.randint(0, 3)})

    rng.shuffle(samples)
    assert len(samples) == 2000

    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop = render_redbox_crop_384(
            img_cache[tp], s["bbox_xyxy"], out_size=384, context_scale=2.5,
            min_crop_side=96.0, rot_k=s["rot_k"], rng=rng, apply_aug=True,
        )
        cp = crops_dir / f"crop_{idx:04d}.png"
        crop.save(str(cp), format="PNG")
        records.append({"idx": idx, "crop_path": str(cp), "label": s["label"], "letter": s["letter"], "kind": s["kind"], "rot_k": s["rot_k"]})

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {"pos": 1000, "neg": 1000, "mined": len(used_mp) + len(used_mnm) + len(used_mbg)}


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

    assert R55_MINED.exists()
    mined = json.loads(R55_MINED.read_text(encoding="utf-8"))

    img_cache: Dict[str, Image.Image] = {}
    s58_stats = _build_crops_for_seed(58, six_tiles, emp_tiles, mined, CACHE_DIR / "crops_train_s58", CACHE_DIR / "crops_train_s58.json", img_cache)
    s59_stats = _build_crops_for_seed(59, six_tiles, emp_tiles, mined, CACHE_DIR / "crops_train_s59", CACHE_DIR / "crops_train_s59.json", img_cache)

    r56_proto = json.loads(R56_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(r56_proto["cached_files"])
    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    # Extract ALL unique P2-final refined boxes across union10 (R50 + R54)
    u8 = json.loads(pathlib.Path(cached_files["r51_union8_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
    zn = json.loads(pathlib.Path(cached_files["r53_z_new_candidates"]["path"]).read_text(encoding="utf-8"))["candidates"]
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

    eval_map: Dict[str, Dict[str, Any]] = {}
    suite_cnt: Counter = Counter()
    def _add(sname: str, cid: str, bb: Optional[List[float]]) -> None:
        if bb is None:
            return
        rk = _box_key(sname, cid, bb)
        if rk not in eval_map:
            eval_map[rk] = {"key": rk, "suite": sname, "case_id": cid, "bbox_xyxy": bb}
            suite_cnt[sname] += 1

    seen_cand = set()
    for src, lst in (("u8", u8), ("z", zn)):
        for c in lst:
            k = c["key"]
            if k in seen_cand:
                continue
            seen_cand.add(k)
            sname, cid = c["suite"], c["case_id"]
            if src == "u8":
                r50_1 = _fuse_pair(r50_u8_p1a[k]["refined_bbox_xyxy"], r50_u8_p1b[k]["refined_bbox_xyxy"], AGREE_IOU)
                r50_2 = _fuse_pair(r50_u8_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_u8_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], AGREE_IOU) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < P2_SHIFT_IOU) else None
            else:
                r50_1 = _fuse_pair(r50_z_p1a[k]["refined_bbox_xyxy"], r50_z_p1b[k]["refined_bbox_xyxy"], AGREE_IOU)
                r50_2 = _fuse_pair(r50_z_p2a[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], r50_z_p2b[_box_key(sname, cid, r50_1)]["refined_bbox_xyxy"], AGREE_IOU) if (r50_1 is not None and _iou(c["bbox_xyxy"], r50_1) < P2_SHIFT_IOU) else None
            _add(sname, cid, r50_2 if r50_2 is not None else r50_1)

            r54_1 = _fuse_pair(r54_p1a[k]["refined_bbox_xyxy"], r54_p1b[k]["refined_bbox_xyxy"], AGREE_IOU)
            r54_2 = _fuse_pair(r54_p2a[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], r54_p2b[_box_key(sname, cid, r54_1)]["refined_bbox_xyxy"], AGREE_IOU) if (r54_1 is not None and _iou(c["bbox_xyxy"], r54_1) < P2_SHIFT_IOU) else None
            _add(sname, cid, r54_2 if r54_2 is not None else r54_1)

    eval_list = [eval_map[k] for k in sorted(eval_map.keys())]
    eval_p = CACHE_DIR / "r57_p2_eval_boxes.json"
    write_json(eval_p, {"total": len(eval_list), "suite_counts": dict(suite_cnt), "boxes": eval_list})

    proto = {
        "schema_version": "phase1_round57_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "r55_mined_meta": {"path": str(R55_MINED), "sha256": sha256_file(R55_MINED)},
        "crop_params": {"out_size": 384, "context_scale": 2.5, "min_crop_side": 96.0, "red_width": 3, "expected_visual_tokens": 144},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "wbf_iou": 0.55, "ref_agree_iou": AGREE_IOU, "p2_shift_iou": P2_SHIFT_IOU},
        "p2_eval_boxes_file": str(eval_p),
        "p2_eval_boxes_sha256": sha256_file(eval_p),
        "arms": {
            "armA_r57_ver384_vis_s58": {
                "seed": 58, "manifest": str(CACHE_DIR / "crops_train_s58.json"), "stats": s58_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
            "armB_r57_ver384_vis_s59": {
                "seed": 59, "manifest": str(CACHE_DIR / "crops_train_s59.json"), "stats": s59_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
        },
        "cached_files": cached_files,
        "template_files": r56_proto["template_files"],
    }
    write_json(ART_DIR / "phase1_round57_frozen_protocol.json", proto)
    print(f"R57_PROTOCOL_OK board_overlap=0 p2_eval_boxes={len(eval_list)} s58={s58_stats} s59={s59_stats}", flush=True)


if __name__ == "__main__":
    main()
