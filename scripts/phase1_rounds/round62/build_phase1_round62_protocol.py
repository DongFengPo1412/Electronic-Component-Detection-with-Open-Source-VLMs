"""Phase 1 Round 62 Protocol: High-Recall Wide-Snap 384x384 Refiner v4 + 1015 Active Anchors (Zero Eval GT Read)."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R50_SCRIPTS, R58_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round50_protocol import _run_rot_unit_test  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R59_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round59-20261129")
R59_RAW = R59_CACHE / "raw"
R60_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round60-20261129\raw")
R61_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round61-20261129\phase1_round61_frozen_protocol.json")
R61_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round62-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round62-20261129")

TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _build_arm_dataset(
    seed: int,
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    six_tiles: Dict[str, Dict[str, Any]],
    emp_tiles: List[str],
    mined_pairs: List[Dict[str, Any]],
    img_cache: Dict[str, Image.Image],
) -> Dict[str, int]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    samples: List[Dict[str, Any]] = []

    mp_pool = list(mined_pairs)
    rng.shuffle(mp_pool)
    used_mp = mp_pool[: min(120, len(mp_pool))]
    for x in used_mp:
        samples.append({**x, "rot_k": rng.randint(0, 3)})

    rem_pos = 1700 - len(used_mp)
    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            bb = b["bbox_xyxy"]
            by_cls[b["label"]].append((tp, bb))
            if max(bb[2] - bb[0], bb[3] - bb[1]) < 36.0:
                by_cls[b["label"]].append((tp, bb))
                by_cls[b["label"]].append((tp, bb))
    for cn in by_cls:
        rng.shuffle(by_cls[cn])

    base_w = {"resistor": 560, "capacitor": 560, "ic": 160, "inductor": 150, "transistor": 140, "diode": 130}
    tot_w = sum(base_w.values())
    quotas = {cn: int(round(rem_pos * w / float(tot_w))) for cn, w in base_w.items()}
    quotas["resistor"] += rem_pos - sum(quotas.values())

    for cls_name, quota in quotas.items():
        pool = by_cls[cls_name]
        for i in range(quota):
            if i > 0 and i % len(pool) == 0:
                rng.shuffle(pool)
            tp, gt_bb = pool[i % len(pool)]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            hard = (i % 20 < 13)  # 65% wide hard offsets, 35% tight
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
                    sx = rng.uniform(-0.55, 0.55) * bw
                    sy = rng.uniform(-0.55, 0.55) * bh
                    scw = rng.uniform(0.60, 1.50)
                    sch = rng.uniform(0.60, 1.50)
                    cx, cy = 0.5 * (x1 + x2) + sx, 0.5 * (y1 + y2) + sy
                    trial = [
                        max(0.0, cx - 0.5 * bw * scw), max(0.0, cy - 0.5 * bh * sch),
                        min(768.0, cx + 0.5 * bw * scw), min(768.0, cy + 0.5 * bh * sch),
                    ]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.15 <= _iou(trial, gt_bb) <= 0.58:
                        cand = trial
                        break
            samples.append({"tile_path": tp, "cand_bb": cand, "gt_bb": gt_bb, "label": cls_name, "rot_k": rng.randint(0, 3)})

    six_list = list(six_tiles.values())
    bg_cnt = 0
    while bg_cnt < 180:
        tinfo = six_list[rng.randrange(len(six_list))]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tinfo["boxes"]) < 0.05:
            samples.append({"tile_path": tinfo["tile_path"], "cand_bb": trial, "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})
            bg_cnt += 1

    for i in range(120):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "cand_bb": [x1, y1, x1 + bw, y1 + bh], "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})

    rng.shuffle(samples)
    assert len(samples) == 2000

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
    return {"total": len(records), "pos": sum(1 for r in records if r["label"] != "none"), "neg": sum(1 for r in records if r["label"] == "none"), "mined_pos": len(used_mp)}


def main() -> None:
    _run_rot_unit_test()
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

    # Extract mined offset pairs on R22 training tiles
    m55 = json.loads(R55_MINED.read_text(encoding="utf-8"))
    mined_pairs: List[Dict[str, Any]] = []
    for x in m55["mined_hard_nm"] + m55["mined_pos"]:
        tp = x["tile_path"]
        if tp not in six_tiles:
            continue
        bb = x["bbox_xyxy"]
        best_i, best_g = 0.0, None
        for g in six_tiles[tp]["boxes"]:
            iv = _iou(bb, g["bbox_xyxy"])
            if iv > best_i:
                best_i, best_g = iv, g
        if best_g is not None and 0.15 <= best_i < 0.75:
            mined_pairs.append({"tile_path": tp, "cand_bb": bb, "gt_bb": best_g["bbox_xyxy"], "label": best_g["label"]})

    img_cache: Dict[str, Image.Image] = {}
    s64_stats = _build_arm_dataset(64, CACHE_DIR / "crops_train_s64", CACHE_DIR / "crops_train_s64.json", six_tiles, emp_tiles, mined_pairs, img_cache)
    s65_stats = _build_arm_dataset(65, CACHE_DIR / "crops_train_s65", CACHE_DIR / "crops_train_s65.json", six_tiles, emp_tiles, mined_pairs, img_cache)

    p61 = json.loads(R61_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(p61["cached_files"])
    r61_v_p = R61_RAW / "stage1_qwen3_r61_ver384v5_tta4.json"
    assert r61_v_p.exists()
    cached_files["r61_ver384v5_tta4"] = {"path": str(r61_v_p), "sha256": sha256_file(r61_v_p)}
    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    verifiers = dict(p61["verifiers"])
    for r61_arm in ("armA_r61_ver384m_vis_s62", "armB_r61_ver384m_vis_s63"):
        rec_p = R61_RAW / f"stage1_qwen3_r61_{r61_arm}_train_receipt.json"
        ckpt = json.loads(rec_p.read_text(encoding="utf-8"))["saved_checkpoints"]["step_550"]
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"]
        verifiers[r61_arm] = ckpt
    assert len(verifiers) == 10

    # Build 1015 active u14 anchors + full R58 8-view boxes
    r59_anchors = json.loads((R59_CACHE / "r59_active_anchors.json").read_text(encoding="utf-8"))["anchors"]
    r59_tta_a = json.loads((R59_RAW / "stage1_qwen3_r59_armA_r58_ref384_vis_s60_tta_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r59_tta_b = json.loads((R59_RAW / "stage1_qwen3_r59_armB_r58_ref384_vis_s61_tta_refined.json").read_text(encoding="utf-8"))["by_cand"]

    r60_cons = json.loads(pathlib.Path(cached_files["r60_rot_tta8_consensus"]["path"]).read_text(encoding="utf-8"))["consensus"]
    r60_a02 = json.loads((R60_RAW / "stage1_qwen3_r60_armA_r58_ref384_vis_s60_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_b02 = json.loads((R60_RAW / "stage1_qwen3_r60_armB_r58_ref384_vis_s61_rot02_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_a13 = json.loads((R60_RAW / "stage1_qwen3_r60_armA_r58_ref384_vis_s60_rot13_refined.json").read_text(encoding="utf-8"))["by_cand"]
    r60_b13 = json.loads((R60_RAW / "stage1_qwen3_r60_armB_r58_ref384_vis_s61_rot13_refined.json").read_text(encoding="utf-8"))["by_cand"]

    anchors: List[Dict[str, Any]] = []
    for a in r59_anchors:
        k = a["key"]
        r58_boxes = list(a["rot0_boxes"])
        for tmap in (r59_tta_a, r59_tta_b):
            for e in tmap.get(k, {}).values():
                if e["bbox_xyxy"] is not None:
                    r58_boxes.append(e["bbox_xyxy"])
        anchors.append({
            "key": k, "suite": a["suite"], "case_id": a["case_id"], "src": a["src"],
            "anchor_bb": a["anchor_bb"], "r58_boxes": r58_boxes,
        })

    for k, rec in r60_cons.items():
        if rec["cons_bb"] is None:
            continue
        r58_boxes = []
        for tmap in (r60_a02, r60_b02, r60_a13, r60_b13):
            for e in tmap.get(k, {}).values():
                if e["bbox_xyxy"] is not None:
                    r58_boxes.append(e["bbox_xyxy"])
        anchors.append({
            "key": k, "suite": rec["suite"], "case_id": rec["case_id"], "src": "rot",
            "anchor_bb": rec["cons_bb"], "r58_boxes": r58_boxes,
        })

    assert len(anchors) == 1015, f"Expected 1015 anchors, got {len(anchors)}"
    anc_p = CACHE_DIR / "r62_active_u14_anchors.json"
    write_json(anc_p, {"total": len(anchors), "anchors": anchors})

    proto = {
        "schema_version": "phase1_round62_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "crop_params": {"out_size": 384, "context_scale": 2.5, "min_crop_side": 96.0, "red_width": 3, "expected_visual_tokens": 144},
        "nms_params": p61["nms_params"],
        "active_anchors_file": str(anc_p),
        "active_anchors_sha256": sha256_file(anc_p),
        "arms": {
            "armA_r62_ref384v4_vis_s64": {
                "seed": 64, "manifest": str(CACHE_DIR / "crops_train_s64.json"), "stats": s64_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 3.0e-5, "min_lr": 3.0e-6, "warmup": 25,
            },
            "armB_r62_ref384v4_vis_s65": {
                "seed": 65, "manifest": str(CACHE_DIR / "crops_train_s65.json"), "stats": s65_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 3.0e-5, "min_lr": 3.0e-6, "warmup": 25,
            },
        },
        "verifiers": verifiers,
        "cached_files": cached_files,
        "template_files": p61["template_files"],
    }
    write_json(ART_DIR / "phase1_round62_frozen_protocol.json", proto)
    print(f"R62_PROTOCOL_OK board_overlap=0 anchors={len(anchors)} verifiers={len(verifiers)} s64={s64_stats} s65={s65_stats}", flush=True)


if __name__ == "__main__":
    main()
