"""Phase 1 Round 64 Protocol: Full 4-Orientation Stage-1 (rot270 -> u16) + Outward-Halo & ISP-Bridged 384px Verifier v6 (Zero Eval GT Read)."""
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R60_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R50_SCRIPTS, R60_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round50_protocol import _run_rot_unit_test  # noqa: E402
from build_phase1_round60_protocol import inv_rot_stage1_768  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R51_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129\raw")
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R60_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129")
R60_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129\phase1_round60_frozen_protocol.json")
R61_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129\r61_mined_ref384_meta.json")
R63_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round63-20261129\phase1_round63_frozen_protocol.json")
R63_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round63-20261129")
R63_RAW = R63_CACHE / "raw"

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round64-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round64-20261129")

SIX_CLASSES = ["capacitor", "resistor", "inductor", "transistor", "diode", "ic"]
CLS_TO_LETTER = {
    "capacitor": "A", "resistor": "B", "inductor": "C",
    "transistor": "D", "diode": "E", "ic": "F", "none": "N",
}
TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def _run_stage1_rot123_pil_unit_test() -> None:
    _run_rot_unit_test()
    img = Image.new("RGB", (768, 768), (16, 16, 16))
    cases = [
        ([0, 0, 768, 768], [115.0, 220.0, 175.0, 255.0]),
        ([0, 0, 416, 416], [115.0, 220.0, 175.0, 255.0]),
        ([352, 352, 768, 768], [510.0, 560.0, 590.0, 610.0]),
    ]
    for win, gt_bb in cases:
        im_w = img.copy()
        ImageDraw.Draw(im_w).rectangle(
            [int(gt_bb[0]), int(gt_bb[1]), int(gt_bb[2]) - 1, int(gt_bb[3]) - 1], fill=(255, 255, 255)
        )
        wx1, wy1, wx2, wy2 = win
        tw, th = float(wx2 - wx1), float(wy2 - wy1)
        crop = im_w.crop((wx1, wy1, wx2, wy2)).resize((768, 768), Image.Resampling.BICUBIC)
        for rot_k in (1, 2, 3):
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


def render_halobox_crop_384(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 384,
    context_scale: float = 2.3,
    min_crop_side: float = 88.0,
    halo_pad: int = 5,
    red_width: int = 2,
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
    if apply_aug and rng is not None:
        if rng.random() < 0.78:
            resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.72, 1.30))
            resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.74, 1.30))
            resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.65, 1.35))
            resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.55, 1.40))
            arr = np.asarray(resized, dtype=np.float32)
            gains = np.array([rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12)], dtype=np.float32)
            resized = Image.fromarray(np.clip(arr * gains, 0.0, 255.0).astype(np.uint8))

        if rng.random() < 0.38:
            ds = rng.randint(176, 264)
            resized = resized.resize((ds, ds), Image.Resampling.BILINEAR).resize((out_size, out_size), Image.Resampling.BICUBIC)
            if rng.random() < 0.65:
                resized = resized.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.40, 1.10)))
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(48, 86))
            buf.seek(0)
            resized = Image.open(buf).convert("RGB")
        elif rng.random() < 0.25:
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(60, 94))
            buf.seek(0)
            resized = Image.open(buf).convert("RGB")

    rx1 = int(round((x1 - ix1) * out_size / float(cw)))
    ry1 = int(round((y1 - iy1) * out_size / float(ch)))
    rx2 = int(round((x2 - ix1) * out_size / float(cw)))
    ry2 = int(round((y2 - iy1) * out_size / float(ch)))

    hx1 = max(1, min(out_size - 6, rx1 - halo_pad))
    hy1 = max(1, min(out_size - 6, ry1 - halo_pad))
    hx2 = min(out_size - 2, max(hx1 + 4, rx2 + halo_pad))
    hy2 = min(out_size - 2, max(hy1 + 4, ry2 + halo_pad))
    ImageDraw.Draw(resized).rectangle([hx1, hy1, hx2, hy2], outline=(255, 32, 32), width=red_width)

    for _ in range(rot_k % 4):
        resized = resized.transpose(Image.Transpose.ROTATE_90)
    return resized


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _build_crops_for_seed(
    seed: int,
    six_tiles: Dict[str, Dict[str, Any]],
    fics_pool: Dict[str, List[Tuple[str, List[float]]]],
    fpic_pool: Dict[str, List[Tuple[str, List[float]]]],
    emp_tiles: List[str],
    m55: Dict[str, Any],
    m61: Dict[str, Any],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    img_cache: Dict[str, Image.Image],
) -> Dict[str, Any]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    six_list = list(six_tiles.values())

    samples: List[Dict[str, Any]] = []

    # 1. Positives (1,120 = 56.0%): 160 deduplicated mined pos + 960 domain-balanced synthetic pos (IoU >= 0.58)
    mp61 = list(m61["mined_pos"])
    mp55 = list(m55["mined_pos"])
    rng.shuffle(mp61)
    rng.shuffle(mp55)
    used_mp: List[Dict[str, Any]] = []
    seen_pos = set()
    for x in mp61 + mp55:
        if len(used_mp) >= 160:
            break
        k = (x["tile_path"], round(x["bbox_xyxy"][0], 1), round(x["bbox_xyxy"][1], 1))
        if k not in seen_pos and x["label"] in SIX_CLASSES:
            seen_pos.add(k)
            used_mp.append({**x, "rot_k": rng.randint(0, 3)})
    samples.extend(used_mp)

    domain_quotas = {
        "resistor": (150, 150),
        "capacitor": (140, 140),
        "ic": (55, 55),
        "inductor": (50, 50),
        "transistor": (42, 43),
        "diode": (43, 42),
    }
    assert sum(qf + qp for qf, qp in domain_quotas.values()) + len(used_mp) == 1120

    for cn, (q_fics, q_fpic) in domain_quotas.items():
        for dom_pool, quota in ((fics_pool[cn], q_fics), (fpic_pool[cn], q_fpic)):
            weighted: List[Tuple[str, List[float]]] = []
            for tp, bb in dom_pool:
                weighted.append((tp, bb))
                if max(bb[2] - bb[0], bb[3] - bb[1]) < 38.0:
                    weighted.append((tp, bb))
            rng.shuffle(weighted)
            for i in range(quota):
                if i > 0 and i % len(weighted) == 0:
                    rng.shuffle(weighted)
                tp, gt_bb = weighted[i % len(weighted)]
                x1, y1, x2, y2 = gt_bb
                bw, bh = x2 - x1, y2 - y1
                cand = list(gt_bb)
                for _ in range(24):
                    dx1, dy1 = rng.uniform(-0.10, 0.10) * bw, rng.uniform(-0.10, 0.10) * bh
                    dx2, dy2 = rng.uniform(-0.10, 0.10) * bw, rng.uniform(-0.10, 0.10) * bh
                    trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.58:
                        cand = trial
                        break
                samples.append({
                    "tile_path": tp, "bbox_xyxy": cand, "label": cn,
                    "letter": CLS_TO_LETTER[cn], "kind": "gt_pos", "rot_k": rng.randint(0, 3),
                })

    # 2. Negatives (880 = 44.0%, label="none", target_text="N"): up to 260 mined (nm filtered <= 0.42 IoU)
    mbg = list(m61["mined_bg"]) + list(m55["mined_hard_bg"])
    mnm_raw = list(m61["mined_nm"]) + list(m55["mined_hard_nm"])
    rng.shuffle(mbg)
    rng.shuffle(mnm_raw)

    mnm_clean: List[Dict[str, Any]] = []
    for x in mnm_raw:
        tp = x["tile_path"]
        if tp in six_tiles and _max_iou(x["bbox_xyxy"], six_tiles[tp]["boxes"]) > 0.42:
            continue
        mnm_clean.append(x)

    used_mneg: List[Dict[str, Any]] = []
    seen_neg = set()
    for x in mbg[:140] + mnm_clean[:140]:
        if len(used_mneg) >= 260:
            break
        k = (x["tile_path"], round(x["bbox_xyxy"][0], 1), round(x["bbox_xyxy"][1], 1))
        if k not in seen_neg:
            seen_neg.add(k)
            used_mneg.append({**x, "label": "none", "letter": "N", "rot_k": rng.randint(0, 3)})
    samples.extend(used_mneg)

    rem_neg = 880 - len(used_mneg)
    n_nm = int(round(rem_neg * 0.40))
    n_ov = int(round(rem_neg * 0.22))
    n_bg = int(round(rem_neg * 0.23))
    n_emp = rem_neg - n_nm - n_ov - n_bg

    # Clean near-misses 0.18..0.40
    cnt = 0
    while cnt < n_nm:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.85) * bw
        sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.85) * bh
        sc = rng.uniform(0.65, 1.35)
        nw, nh = max(6.0, bw * sc), max(6.0, bh * sc)
        trial = [max(0.0, cx + sx - 0.5 * nw), max(0.0, cy + sy - 0.5 * nh), min(768.0, cx + sx + 0.5 * nw), min(768.0, cy + sy + 0.5 * nh)]
        if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.18 <= _max_iou(trial, tile["boxes"]) <= 0.40:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_nm", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Oversized 1.8x..3.0x (0.10..0.40)
    cnt = 0
    while cnt < n_ov:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        nw, nh = min(320.0, bw * rng.uniform(1.8, 3.0)), min(320.0, bh * rng.uniform(1.8, 3.0))
        dx, dy = rng.uniform(-0.22, 0.22) * nw, rng.uniform(-0.22, 0.22) * nh
        trial = [max(0.0, cx + dx - 0.5 * nw), max(0.0, cy + dy - 0.5 * nh), min(768.0, cx + dx + 0.5 * nw), min(768.0, cy + dy + 0.5 * nh)]
        if trial[2] - trial[0] >= 12.0 and trial[3] - trial[1] >= 12.0 and 0.10 <= _max_iou(trial, tile["boxes"]) <= 0.40:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_ov", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Pure PCB BG on six_tiles (< 0.05)
    cnt = 0
    while cnt < n_bg:
        tile = rng.choice(six_list)
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tile["boxes"]) < 0.05:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_bg", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Empty tiles
    for i in range(n_emp):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "bbox_xyxy": [x1, y1, x1 + bw, y1 + bh], "label": "none", "letter": "N", "kind": "syn_emp", "rot_k": rng.randint(0, 3)})

    rng.shuffle(samples)
    assert len(samples) == 2000

    records: List[Dict[str, Any]] = []
    cls_counts: Dict[str, int] = defaultdict(int)
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop = render_halobox_crop_384(
            img_cache[tp], s["bbox_xyxy"], out_size=384, context_scale=2.3, min_crop_side=88.0,
            halo_pad=5, red_width=2, rot_k=s["rot_k"], rng=rng, apply_aug=True,
        )
        out_img = crops_dir / f"crop_{idx:04d}.png"
        crop.save(out_img, format="PNG")
        records.append({"idx": idx, "image_path": str(out_img), "label": s["label"], "target_text": s["letter"], "kind": s["kind"]})
        cls_counts[s["label"]] += 1

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {
        "total": len(records),
        "pos": sum(1 for r in records if r["label"] != "none"),
        "neg": sum(1 for r in records if r["label"] == "none"),
        "mined_pos": len(used_mp),
        "mined_neg": len(used_mneg),
        "per_class": dict(cls_counts),
    }


def main() -> None:
    _run_stage1_rot123_pil_unit_test()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA
    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]

    six_tiles: Dict[str, Dict[str, Any]] = {}
    fics_pool: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    fpic_pool: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    emp_tiles: List[str] = []
    seen_boxes = set()
    train_boards = set()

    for st in steps:
        for ms in st["micro_steps"]:
            train_boards.add(ms["physical_board"])
            tp = ms["tile_png_path"]
            if ms["category"] in ("six", "target"):
                is_fics = ms["physical_board"].startswith("s")
                if tp not in six_tiles:
                    six_tiles[tp] = {"tile_path": tp, "boxes": []}
                for m in re.finditer(r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([a-z]+)"', ms["target_text"]):
                    x1, y1, x2, y2 = [int(v) * 768.0 / 1000.0 for v in m.groups()[:4]]
                    lbl = m.group(5)
                    if lbl not in SIX_CLASSES:
                        continue
                    dedup_k = (tp, lbl, round(x1, 1), round(y1, 1))
                    if dedup_k in seen_boxes:
                        continue
                    seen_boxes.add(dedup_k)
                    bb = [x1, y1, x2, y2]
                    six_tiles[tp]["boxes"].append({"label": lbl, "bbox_xyxy": bb})
                    (fics_pool if is_fics else fpic_pool)[lbl].append((tp, bb))
            elif ms["category"] == "empty" and tp not in emp_tiles:
                emp_tiles.append(tp)

    eval_boards = set()
    for p, key in (
        (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
        (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
    ):
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            eval_boards.add(c["family"])
    assert len(train_boards & eval_boards) == 0, f"Board overlap: {train_boards & eval_boards}"

    for cn in SIX_CLASSES:
        assert len(fics_pool[cn]) > 0 and len(fpic_pool[cn]) > 0, f"Empty pool for {cn}"

    m55 = json.loads(R55_MINED.read_text(encoding="utf-8"))
    m61 = json.loads(R61_MINED.read_text(encoding="utf-8"))
    img_cache: Dict[str, Image.Image] = {}
    s68_stats = _build_crops_for_seed(68, six_tiles, fics_pool, fpic_pool, emp_tiles, m55, m61, CACHE_DIR / "crops_train_s68", CACHE_DIR / "crops_train_s68.json", img_cache)
    s69_stats = _build_crops_for_seed(69, six_tiles, fics_pool, fpic_pool, emp_tiles, m55, m61, CACHE_DIR / "crops_train_s69", CACHE_DIR / "crops_train_s69.json", img_cache)

    p60 = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    p63 = json.loads(R63_PROTO.read_text(encoding="utf-8"))

    for grp_name in ("stage1_ckpts", "refiners_r58", "verifiers"):
        for k, ckpt in p60[grp_name].items():
            wp = pathlib.Path(ckpt["weights_file"])
            assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"SHA mismatch {grp_name}/{k}"

    cls6_ckpts: Dict[str, Any] = {}
    for arm in ("armA_r63_cls384_bal_s66", "armB_r63_cls384_bal_s67"):
        rec = json.loads((R63_RAW / f"stage1_qwen3_r63_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        cinfo = rec["saved_checkpoints"]["step_450"]
        assert sha256_file(pathlib.Path(cinfo["weights_file"])) == cinfo["weights_sha256"]
        cls6_ckpts[arm] = cinfo

    cached_files = dict(p63["cached_files"])
    extra_cache = {
        "r60_rot_new_candidates": R60_CACHE / "r60_rot_new_candidates.json",
        "r63_pools": pathlib.Path(p63["pools_file"]),
        "r63_eval_boxes": pathlib.Path(p63["eval_boxes_file"]),
        "r63_cls384_bal_tta4": R63_RAW / "stage1_qwen3_r63_cls384_bal_tta4.json",
        "r51_r49ver_on_orig": R51_RAW / "stage1_qwen3_r51_r49ver_on_orig.json",
    }
    for k, p in extra_cache.items():
        assert p.exists(), f"Missing {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    proto = {
        "schema_version": "phase1_round64_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "rot270_stage1_params": {
            "rots": [3],
            "quad_frac": 416.0 / 768.0,
            "cut_margin": 4.0,
            "max_tile_box_ratio": 0.85,
            "max_new_tokens": 512,
            "no_repeat_ngram_size": 24,
            "dedup_iou": 0.55,
        },
        "crop_params": p60["crop_params"],
        "halo_crop_params": {
            "out_size": 384,
            "context_scale": 2.3,
            "min_crop_side": 88.0,
            "halo_pad": 5,
            "red_width": 2,
            "expected_visual_tokens": 144,
        },
        "nms_params": p63["nms_params"],
        "stage1_ckpts": p60["stage1_ckpts"],
        "refiners_r58": p60["refiners_r58"],
        "verifiers": p60["verifiers"],
        "cls6_ckpts": cls6_ckpts,
        "arms": {
            "armA_r64_ver384_halo_s68": {
                "seed": 68,
                "manifest": str(CACHE_DIR / "crops_train_s68.json"),
                "stats": s68_stats,
                "target_modules": TARGET_MODULES_VIS_LLM,
                "expected_vis_modules": 104,
                "grad_accum": 4,
                "total_updates": 500,
                "peak_lr": 2.5e-5,
                "min_lr": 2.5e-6,
                "warmup": 25,
            },
            "armB_r64_ver384_halo_s69": {
                "seed": 69,
                "manifest": str(CACHE_DIR / "crops_train_s69.json"),
                "stats": s69_stats,
                "target_modules": TARGET_MODULES_VIS_LLM,
                "expected_vis_modules": 104,
                "grad_accum": 4,
                "total_updates": 500,
                "peak_lr": 2.5e-5,
                "min_lr": 2.5e-6,
                "warmup": 25,
            },
        },
        "cached_files": cached_files,
        "template_files": p63["template_files"],
    }
    write_json(ART_DIR / "phase1_round64_frozen_protocol.json", proto)
    print(f"R64_PROTOCOL_OK board_overlap=0 s68={s68_stats} s69={s69_stats}", flush=True)


if __name__ == "__main__":
    main()
