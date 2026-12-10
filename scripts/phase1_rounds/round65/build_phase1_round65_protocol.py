"""Phase 1 Round 65 Protocol: Cross-Res/Cross-Geometry Teacher-Student KD (Verifier v7) + Fast Authentic Stage-1 Pools."""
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
R51_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R51_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round51_protocol import SUITES, _stage1_path  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R61_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129\r61_mined_ref384_meta.json")
R64_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round64-20261129\phase1_round64_frozen_protocol.json")
R64_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round64-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round65-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round65-20261129")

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


def render_tight_halo_crop_384(
    rgb: Image.Image,
    bbox_xyxy: List[float],
    out_size: int = 384,
    context_scale: float = 2.4,
    min_crop_side: float = 92.0,
    halo_pad: int = 2,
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
        if rng.random() < 0.75:
            resized = ImageEnhance.Brightness(resized).enhance(rng.uniform(0.75, 1.28))
            resized = ImageEnhance.Contrast(resized).enhance(rng.uniform(0.76, 1.28))
            resized = ImageEnhance.Color(resized).enhance(rng.uniform(0.68, 1.32))
            resized = ImageEnhance.Sharpness(resized).enhance(rng.uniform(0.65, 1.35))
            arr = np.asarray(resized, dtype=np.float32)
            gains = np.array([rng.uniform(0.90, 1.10), rng.uniform(0.90, 1.10), rng.uniform(0.90, 1.10)], dtype=np.float32)
            resized = Image.fromarray(np.clip(arr * gains, 0.0, 255.0).astype(np.uint8))

        if rng.random() < 0.12:
            ds = rng.randint(256, 320)
            resized = resized.resize((ds, ds), Image.Resampling.BILINEAR).resize((out_size, out_size), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(62, 92))
            buf.seek(0)
            resized = Image.open(buf).convert("RGB")
        elif rng.random() < 0.22:
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=rng.randint(68, 95))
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


def _build_kd_base_specs(
    six_tiles: Dict[str, Dict[str, Any]],
    fics_pool: Dict[str, List[Tuple[str, List[float]]]],
    fpic_pool: Dict[str, List[Tuple[str, List[float]]]],
    emp_tiles: List[str],
    m55: Dict[str, Any],
    m61: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(6500)
    six_list = list(six_tiles.values())
    specs: List[Dict[str, Any]] = []

    # 1. Positives (1,240 = 56.4%): 200 mined pos + 1,040 balanced synthetic (50:50 FICS:FPIC)
    mp61 = list(m61["mined_pos"])
    mp55 = list(m55["mined_pos"])
    rng.shuffle(mp61)
    rng.shuffle(mp55)
    used_mp: List[Dict[str, Any]] = []
    seen_pos = set()
    for x in mp61 + mp55:
        if len(used_mp) >= 200:
            break
        k = (x["tile_path"], round(x["bbox_xyxy"][0], 1), round(x["bbox_xyxy"][1], 1))
        if k not in seen_pos and x["label"] in SIX_CLASSES:
            seen_pos.add(k)
            used_mp.append({"tile_path": x["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in x["bbox_xyxy"]], "label": x["label"], "letter": CLS_TO_LETTER[x["label"]], "kind": x.get("kind", "mined_pos")})
    specs.extend(used_mp)

    domain_quotas = {
        "resistor": (170, 170),
        "capacitor": (160, 160),
        "ic": (55, 55),
        "inductor": (50, 50),
        "transistor": (42, 43),
        "diode": (43, 42),
    }
    assert sum(qf + qp for qf, qp in domain_quotas.values()) + len(used_mp) == 1240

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
                    dx1, dy1 = rng.uniform(-0.095, 0.095) * bw, rng.uniform(-0.095, 0.095) * bh
                    dx2, dy2 = rng.uniform(-0.095, 0.095) * bw, rng.uniform(-0.095, 0.095) * bh
                    trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.60:
                        cand = trial
                        break
                specs.append({"tile_path": tp, "bbox_xyxy": [round(float(v), 2) for v in cand], "label": cn, "letter": CLS_TO_LETTER[cn], "kind": "gt_pos"})

    # 2. Negatives (960 = 43.6%, label="none", letter="N")
    mbg = list(m61["mined_bg"]) + list(m55["mined_hard_bg"])
    mnm_raw = list(m61["mined_nm"]) + list(m55["mined_hard_nm"])
    rng.shuffle(mbg)
    rng.shuffle(mnm_raw)
    mnm_clean = [x for x in mnm_raw if x["tile_path"] not in six_tiles or _max_iou(x["bbox_xyxy"], six_tiles[x["tile_path"]]["boxes"]) <= 0.40]

    used_mneg: List[Dict[str, Any]] = []
    seen_neg = set()
    for x in mbg[:140] + mnm_clean[:140]:
        if len(used_mneg) >= 260:
            break
        k = (x["tile_path"], round(x["bbox_xyxy"][0], 1), round(x["bbox_xyxy"][1], 1))
        if k not in seen_neg:
            seen_neg.add(k)
            used_mneg.append({"tile_path": x["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in x["bbox_xyxy"]], "label": "none", "letter": "N", "kind": x.get("kind", "mined_neg")})
    specs.extend(used_mneg)

    rem_neg = 960 - len(used_mneg)
    n_nm = int(round(rem_neg * 0.42))
    n_ov = int(round(rem_neg * 0.22))
    n_bg = int(round(rem_neg * 0.21))
    n_emp = rem_neg - n_nm - n_ov - n_bg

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
            specs.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_nm"})
            cnt += 1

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
            specs.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_ov"})
            cnt += 1

    cnt = 0
    while cnt < n_bg:
        tile = rng.choice(six_list)
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tile["boxes"]) < 0.05:
            specs.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_bg"})
            cnt += 1

    for i in range(n_emp):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        specs.append({"tile_path": tp, "bbox_xyxy": [round(float(v), 2) for v in (x1, y1, x1 + bw, y1 + bh)], "label": "none", "letter": "N", "kind": "syn_emp"})

    assert len(specs) == 2200
    cls_counts: Dict[str, int] = defaultdict(int)
    for idx, s in enumerate(specs):
        s["spec_idx"] = idx
        cls_counts[s["label"]] += 1

    stats = {
        "total": len(specs),
        "pos": sum(1 for s in specs if s["label"] != "none"),
        "neg": sum(1 for s in specs if s["label"] == "none"),
        "mined_pos": len(used_mp),
        "mined_neg": len(used_mneg),
        "per_class": dict(cls_counts),
    }
    return specs, stats


def _render_student_crops(
    seed: int,
    base_specs: List[Dict[str, Any]],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    img_cache: Dict[str, Image.Image],
) -> Dict[str, Any]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    ordered = list(base_specs)
    rng.shuffle(ordered)

    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(ordered):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        rot_k = rng.randint(0, 3)
        crop = render_tight_halo_crop_384(
            img_cache[tp], s["bbox_xyxy"], out_size=384, context_scale=2.4, min_crop_side=92.0,
            halo_pad=2, red_width=2, rot_k=rot_k, rng=rng, apply_aug=True,
        )
        out_img = crops_dir / f"crop_{idx:04d}.png"
        crop.save(out_img, format="PNG")
        records.append({
            "idx": idx,
            "spec_idx": s["spec_idx"],
            "image_path": str(out_img),
            "label": s["label"],
            "target_text": s["letter"],
            "kind": s["kind"],
        })
    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {"total": len(records), "seed": seed}


def _build_fast_s1_pool(views: Tuple[str, ...], prefix: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    timing_by_suite: Dict[str, Any] = {}
    cnt_by_suite: Dict[str, int] = {}

    for suite in SUITES:
        case_order: List[str] = []
        by_case_view: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        wall_total_s = 0.0
        n_six_cases = 0

        for view in views:
            p = _stage1_path(view, suite)
            assert p.exists(), f"Missing {p}"
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row["task"] != "six_class":
                    continue
                cid = row["case_id"]
                if cid not in case_order:
                    case_order.append(cid)
                wall_total_s += float(row.get("wall_s", row.get("wall_seconds", 0.0)))
                by_case_view[(cid, view)] = row.get("predictions_in_scope", [])

        n_six_cases = len(case_order)
        s_cnt = 0
        for cid in case_order:
            clusters: List[Dict[str, Any]] = []
            for view in views:
                for b in by_case_view.get((cid, view), []):
                    bb = [float(v) for v in b["bbox_xyxy"]]
                    best_idx, best_iou = -1, 0.0
                    for idx, cl in enumerate(clusters):
                        if view in cl["views"]:
                            continue
                        iv = _iou(bb, cl["mean_bbox"])
                        if iv >= 0.50 and iv > best_iou:
                            best_iou, best_idx = iv, idx
                    if best_idx >= 0:
                        cl = clusters[best_idx]
                        cl["boxes"].append(bb)
                        cl["views"].add(view)
                        n = float(len(cl["boxes"]))
                        cl["mean_bbox"] = [sum(x[j] for x in cl["boxes"]) / n for j in range(4)]
                    else:
                        clusters.append({"boxes": [bb], "views": {view}, "mean_bbox": bb})

            for idx, cl in enumerate(clusters):
                mbb = [round(v, 2) for v in cl["mean_bbox"]]
                cands.append({
                    "key": f"{prefix}|{suite}|{cid}|{idx}",
                    "suite": suite, "case_id": cid, "pool": prefix,
                    "bbox_xyxy": mbb, "s1_votes": len(cl["boxes"]),
                })
                s_cnt += 1
        cnt_by_suite[suite] = s_cnt
        timing_by_suite[suite] = {"six_cases": n_six_cases, "s1_total_wall_s": round(wall_total_s, 3), "s1_per_case_s": round(wall_total_s / max(1, n_six_cases), 3)}

    return cands, {"total": len(cands), "by_suite": cnt_by_suite, "s1_timing": timing_by_suite}


def main() -> None:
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

    m55 = json.loads(R55_MINED.read_text(encoding="utf-8"))
    m61 = json.loads(R61_MINED.read_text(encoding="utf-8"))

    base_specs, base_stats = _build_kd_base_specs(six_tiles, fics_pool, fpic_pool, emp_tiles, m55, m61)
    specs_p = CACHE_DIR / "r65_kd_base_specs.json"
    write_json(specs_p, {"stats": base_stats, "specs": base_specs})

    img_cache: Dict[str, Image.Image] = {}
    s70_stats = _render_student_crops(70, base_specs, CACHE_DIR / "crops_train_s70", CACHE_DIR / "crops_train_s70.json", img_cache)
    s71_stats = _render_student_crops(71, base_specs, CACHE_DIR / "crops_train_s71", CACHE_DIR / "crops_train_s71.json", img_cache)

    fast5_cands, fast5_meta = _build_fast_s1_pool(("g_r22", "q_r22"), "fast5")
    med10_cands, med10_meta = _build_fast_s1_pool(("g_r22", "q_r22", "g_r27", "q_r27"), "med10")
    fast_pools_p = CACHE_DIR / "r65_fast_s1_pools.json"
    write_json(fast_pools_p, {
        "fast5_meta": fast5_meta, "med10_meta": med10_meta,
        "fast5_r22": fast5_cands, "med10_r22r27": med10_cands,
    })

    p64 = json.loads(R64_PROTO.read_text(encoding="utf-8"))
    for grp in ("stage1_ckpts", "refiners_r58", "verifiers", "cls6_ckpts"):
        for k, ckpt in p64[grp].items():
            wp = pathlib.Path(ckpt["weights_file"])
            assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"SHA mismatch {grp}/{k}"

    r64_ver6_ckpts: Dict[str, Any] = {}
    for arm in ("armA_r64_ver384_halo_s68", "armB_r64_ver384_halo_s69"):
        rec = json.loads((R64_RAW / f"stage1_qwen3_r64_{arm}_train_receipt.json").read_text(encoding="utf-8"))
        cinfo = rec["saved_checkpoints"]["step_500"]
        assert sha256_file(pathlib.Path(cinfo["weights_file"])) == cinfo["weights_sha256"]
        r64_ver6_ckpts[arm] = cinfo

    cached_files = dict(p64["cached_files"])
    extra_cache = {
        "r64_rot270_tta8_consensus": R64_RAW / "stage1_qwen3_r64_rot270_tta8_consensus.json",
        "r64_rot270_ver8_cls6_tta4": R64_RAW / "stage1_qwen3_r64_rot270_ver8_cls6_tta4.json",
        "r64_ver6_halo_tta4": R64_RAW / "stage1_qwen3_r64_ver6_halo_tta4.json",
        "r65_kd_base_specs": specs_p,
        "r65_fast_s1_pools": fast_pools_p,
    }
    for k, p in extra_cache.items():
        assert p.exists(), f"Missing {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    proto = {
        "schema_version": "phase1_round65_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "kd_params": {"temperature": 2.0, "alpha_ce": 0.55, "alpha_kd": 0.45, "base_stats": base_stats},
        "crop_params": p64["crop_params"],
        "halo_crop_params": p64["halo_crop_params"],
        "kd_crop_params": {"out_size": 384, "context_scale": 2.4, "min_crop_side": 92.0, "halo_pad": 2, "red_width": 2, "expected_visual_tokens": 144},
        "nms_params": p64["nms_params"],
        "stage1_ckpts": p64["stage1_ckpts"],
        "refiners_r58": p64["refiners_r58"],
        "verifiers": p64["verifiers"],
        "cls6_ckpts": p64["cls6_ckpts"],
        "r64_ver6_ckpts": r64_ver6_ckpts,
        "arms": {
            "armA_r65_ver384_kd_s70": {
                "seed": 70, "manifest": str(CACHE_DIR / "crops_train_s70.json"), "stats": {**base_stats, **s70_stats},
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "total_updates": 550, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
            "armB_r65_ver384_kd_s71": {
                "seed": 71, "manifest": str(CACHE_DIR / "crops_train_s71.json"), "stats": {**base_stats, **s71_stats},
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "total_updates": 550, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
        },
        "fast5_meta": fast5_meta,
        "med10_meta": med10_meta,
        "cached_files": cached_files,
        "template_files": p64["template_files"],
    }
    write_json(ART_DIR / "phase1_round65_frozen_protocol.json", proto)
    print(f"R65_PROTOCOL_OK board_overlap=0 kd_specs={base_stats['total']} fast5={fast5_meta['total']} med10={med10_meta['total']}", flush=True)


if __name__ == "__main__":
    main()
