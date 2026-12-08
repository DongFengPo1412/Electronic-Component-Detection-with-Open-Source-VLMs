"""Phase 1 Round 61 Protocol & Self-Mined 384x384 Verifier v5 Dataset Builder (Zero Eval GT Read)."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from PIL import Image

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R57_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round57-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R57_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round57_protocol import render_redbox_crop_384  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R60_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129\phase1_round60_frozen_protocol.json")
R60_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round61-20261129")

CLS_TO_LETTER = {
    "capacitor": "A", "resistor": "B", "inductor": "C",
    "transistor": "D", "diode": "E", "ic": "F", "none": "N",
}
TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def _build_crops_for_seed(
    seed: int,
    six_tiles: Dict[str, Dict[str, Any]],
    emp_tiles: List[str],
    m55: Dict[str, Any],
    m61: Dict[str, Any],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    img_cache: Dict[str, Image.Image],
) -> Dict[str, int]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    six_list = list(six_tiles.values())

    samples: List[Dict[str, Any]] = []

    # 1. Positives (1100): up to 220 mined (R61 first, then R55) + synthetic tight IoU>=0.72
    mp61 = list(m61["mined_pos"])
    mp55 = list(m55["mined_pos"])
    rng.shuffle(mp61)
    rng.shuffle(mp55)
    used_mp: List[Dict[str, Any]] = []
    seen_pos = set()
    for x in mp61 + mp55:
        if len(used_mp) >= 220:
            break
        k = (x["tile_path"], round(x["bbox_xyxy"][0], 1), round(x["bbox_xyxy"][1], 1))
        if k not in seen_pos:
            seen_pos.add(k)
            used_mp.append({**x, "rot_k": rng.randint(0, 3)})
    samples.extend(used_mp)

    rem_pos = 1100 - len(used_mp)
    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            bb = b["bbox_xyxy"]
            by_cls[b["label"]].append((tp, bb))
            if max(bb[2] - bb[0], bb[3] - bb[1]) < 40.0:
                by_cls[b["label"]].append((tp, bb))
    for cn in by_cls:
        rng.shuffle(by_cls[cn])

    weights = [("resistor", 0.34), ("capacitor", 0.30), ("ic", 0.10), ("inductor", 0.10), ("diode", 0.08), ("transistor", 0.08)]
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
            for _ in range(20):
                dx1, dy1 = rng.uniform(-0.075, 0.075) * bw, rng.uniform(-0.075, 0.075) * bh
                dx2, dy2 = rng.uniform(-0.075, 0.075) * bw, rng.uniform(-0.075, 0.075) * bh
                trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.72:
                    cand = trial
                    break
            samples.append({"tile_path": tp, "bbox_xyxy": cand, "label": cls_name, "letter": CLS_TO_LETTER[cls_name], "kind": "gt_pos", "rot_k": rng.randint(0, 3)})

    # 2. Negatives (1100): up to 380 mined (NM first, then BG) + synthetic
    mnm = list(m61["mined_nm"]) + list(m55["mined_hard_nm"])
    mbg = list(m61["mined_bg"]) + list(m55["mined_hard_bg"])
    rng.shuffle(mnm)
    rng.shuffle(mbg)
    used_mneg: List[Dict[str, Any]] = []
    for x in mnm[:200] + mbg[:200]:
        if len(used_mneg) >= 380:
            break
        used_mneg.append({**x, "rot_k": rng.randint(0, 3)})
    samples.extend(used_mneg)

    rem_neg = 1100 - len(used_mneg)
    n_nm = int(round(rem_neg * 0.50))
    n_ov = int(round(rem_neg * 0.15))
    n_half = int(round(rem_neg * 0.15))
    n_bg = int(round(rem_neg * 0.10))
    n_emp = rem_neg - n_nm - n_ov - n_half - n_bg

    # Tight near-misses 0.30..0.47
    cnt = 0
    while cnt < n_nm:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.72) * bw
        sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.72) * bh
        sc = rng.uniform(0.70, 1.35)
        nw, nh = max(6.0, bw * sc), max(6.0, bh * sc)
        trial = [max(0.0, cx + sx - 0.5 * nw), max(0.0, cy + sy - 0.5 * nh), min(768.0, cx + sx + 0.5 * nw), min(768.0, cy + sy + 0.5 * nh)]
        if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.30 <= _max_iou(trial, tile["boxes"]) <= 0.47:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_nm", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Oversized 1.8x..3.0x
    cnt = 0
    while cnt < n_ov:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        nw, nh = bw * rng.uniform(1.8, 3.0), bh * rng.uniform(1.8, 3.0)
        trial = [max(0.0, cx - 0.5 * nw), max(0.0, cy - 0.5 * nh), min(768.0, cx + 0.5 * nw), min(768.0, cy + 0.5 * nh)]
        if trial[2] - trial[0] >= 12.0 and trial[3] - trial[1] >= 12.0 and _max_iou(trial, tile["boxes"]) <= 0.45:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_ov", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Half-boxes 0.45x..0.65x
    cnt = 0
    while cnt < n_half:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]) + rng.uniform(-0.22, 0.22) * bw, 0.5 * (gt_bb[1] + gt_bb[3]) + rng.uniform(-0.22, 0.22) * bh
        nw, nh = max(6.0, bw * rng.uniform(0.45, 0.65)), max(6.0, bh * rng.uniform(0.45, 0.65))
        trial = [max(0.0, cx - 0.5 * nw), max(0.0, cy - 0.5 * nh), min(768.0, cx + 0.5 * nw), min(768.0, cy + 0.5 * nh)]
        if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.20 <= _max_iou(trial, tile["boxes"]) <= 0.47:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_half", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Pure BG
    cnt = 0
    while cnt < n_bg:
        tile = rng.choice(six_list)
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tile["boxes"]) < 0.05:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": trial, "label": "none", "letter": "N", "kind": "syn_bg", "rot_k": rng.randint(0, 3)})
            cnt += 1

    # Empty tile
    for i in range(n_emp):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "bbox_xyxy": [x1, y1, x1 + bw, y1 + bh], "label": "none", "letter": "N", "kind": "syn_emp", "rot_k": rng.randint(0, 3)})

    rng.shuffle(samples)
    assert len(samples) == 2200

    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop = render_redbox_crop_384(img_cache[tp], s["bbox_xyxy"], out_size=384, context_scale=2.5, min_crop_side=96.0, rot_k=s["rot_k"], rng=rng, apply_aug=True)
        out_img = crops_dir / f"crop_{idx:04d}.png"
        crop.save(out_img, format="PNG")
        records.append({"idx": idx, "image_path": str(out_img), "label": s["label"], "target_text": s["letter"], "kind": s["kind"]})

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {"total": len(records), "pos": sum(1 for r in records if r["label"] != "none"), "neg": sum(1 for r in records if r["label"] == "none"), "mined_pos": len(used_mp), "mined_neg": len(used_mneg)}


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
    assert len(train_boards & eval_boards) == 0

    m55 = json.loads(R55_MINED.read_text(encoding="utf-8"))
    m61 = json.loads((CACHE_DIR / "r61_mined_ref384_meta.json").read_text(encoding="utf-8"))
    img_cache: Dict[str, Image.Image] = {}
    s62_stats = _build_crops_for_seed(62, six_tiles, emp_tiles, m55, m61, CACHE_DIR / "crops_train_s62", CACHE_DIR / "crops_train_s62.json", img_cache)
    s63_stats = _build_crops_for_seed(63, six_tiles, emp_tiles, m55, m61, CACHE_DIR / "crops_train_s63", CACHE_DIR / "crops_train_s63.json", img_cache)

    p60 = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(p60["cached_files"])
    for k, p in (
        ("r60_rot_tta8_consensus", R60_RAW / "stage1_qwen3_r60_rot_tta8_consensus.json"),
        ("r60_ver8_tta4", R60_RAW / "stage1_qwen3_r60_ver8_tta4.json"),
    ):
        assert p.exists()
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}
    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    r59_cons = json.loads(pathlib.Path(cached_files["r59_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    r60_cons = json.loads(pathlib.Path(cached_files["r60_rot_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]

    eval_map: Dict[str, Dict[str, Any]] = {}
    for rec in list(r59_cons.values()) + list(r60_cons.values()):
        bb = rec["cons_bb"]
        if bb is not None:
            rk = _box_key(rec["suite"], rec["case_id"], bb)
            if rk not in eval_map:
                eval_map[rk] = {"key": rk, "suite": rec["suite"], "case_id": rec["case_id"], "bbox_xyxy": bb}
    eval_list = [eval_map[k] for k in sorted(eval_map.keys())]
    eval_p = CACHE_DIR / "r61_eval_boxes.json"
    write_json(eval_p, {"total": len(eval_list), "boxes": eval_list})

    proto = {
        "schema_version": "phase1_round61_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "crop_params": {"out_size": 384, "context_scale": 2.5, "min_crop_side": 96.0, "red_width": 3, "expected_visual_tokens": 144},
        "nms_params": p60["nms_params"],
        "eval_boxes_file": str(eval_p),
        "eval_boxes_sha256": sha256_file(eval_p),
        "arms": {
            "armA_r61_ver384m_vis_s62": {
                "seed": 62, "manifest": str(CACHE_DIR / "crops_train_s62.json"), "stats": s62_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
            "armB_r61_ver384m_vis_s63": {
                "seed": 63, "manifest": str(CACHE_DIR / "crops_train_s63.json"), "stats": s63_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
        },
        "verifiers": p60["verifiers"],
        "cached_files": cached_files,
        "template_files": p60["template_files"],
    }
    write_json(ART_DIR / "phase1_round61_frozen_protocol.json", proto)
    print(f"R61_PROTOCOL_OK board_overlap=0 eval_boxes={len(eval_list)} s62={s62_stats} s63={s63_stats}", flush=True)


if __name__ == "__main__":
    main()
