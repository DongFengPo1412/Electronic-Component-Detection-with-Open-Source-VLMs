"""Phase 1 Round 66 Protocol: Teacher-Denoised Hard-CE Tight-Halo (+2px) Verifier v8 + Wide-Snap Fast5 Refiner Bridge."""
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
R65_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round65-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS, R65_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from build_phase1_round65_protocol import render_tight_halo_crop_384  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R62_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round62-20261129\raw")
R65_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round65-20261129\phase1_round65_frozen_protocol.json")
R65_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round65-20261129")
R65_RAW = R65_CACHE / "raw"

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round66-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round66-20261129")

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


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _build_denoised_crops_for_seed(
    seed: int,
    denoised_pos: List[Dict[str, Any]],
    denoised_neg: List[Dict[str, Any]],
    six_tiles: Dict[str, Dict[str, Any]],
    fics_pool: Dict[str, List[Tuple[str, List[float]]]],
    fpic_pool: Dict[str, List[Tuple[str, List[float]]]],
    emp_tiles: List[str],
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    img_cache: Dict[str, Image.Image],
) -> Dict[str, Any]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    six_list = list(six_tiles.values())

    # 1. Exact 1,120 clean positives (56.0%)
    pos_pool = [dict(x) for x in denoised_pos]
    rng.shuffle(pos_pool)
    samples: List[Dict[str, Any]] = pos_pool[:1120]
    need_pos = 1120 - len(samples)
    if need_pos > 0:
        cls_w = [("resistor", 0.30), ("capacitor", 0.28), ("ic", 0.12), ("inductor", 0.10), ("transistor", 0.10), ("diode", 0.10)]
        weighted_dom: Dict[Tuple[str, str], List[Tuple[str, List[float]]]] = {}
        for cn in SIX_CLASSES:
            for dname, dpool in (("fics", fics_pool[cn]), ("fpic", fpic_pool[cn])):
                wl = []
                for tp, bb in dpool:
                    wl.append((tp, bb))
                    if max(bb[2] - bb[0], bb[3] - bb[1]) < 38.0:
                        wl.append((tp, bb))
                weighted_dom[(cn, dname)] = wl
        for i in range(need_pos):
            r = rng.random()
            cum = 0.0
            chosen_cn = "resistor"
            for cn, w in cls_w:
                cum += w
                if r <= cum:
                    chosen_cn = cn
                    break
            dname = "fics" if (i % 2 == 0) else "fpic"
            tp, gt_bb = rng.choice(weighted_dom[(chosen_cn, dname)])
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            cand = list(gt_bb)
            for _ in range(20):
                dx1, dy1 = rng.uniform(-0.06, 0.06) * bw, rng.uniform(-0.06, 0.06) * bh
                dx2, dy2 = rng.uniform(-0.06, 0.06) * bw, rng.uniform(-0.06, 0.06) * bh
                trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.70:
                    cand = trial
                    break
            samples.append({
                "tile_path": tp, "bbox_xyxy": [round(float(v), 2) for v in cand],
                "label": chosen_cn, "letter": CLS_TO_LETTER[chosen_cn], "kind": "gt_clean_topup",
            })

    # 2. Exact 880 clean negatives (44.0%)
    neg_pool = [dict(x) for x in denoised_neg]
    rng.shuffle(neg_pool)
    kept_neg = neg_pool[:880]
    need_neg = 880 - len(kept_neg)
    need_bg = need_neg // 2
    need_emp = need_neg - need_bg

    cnt = 0
    while cnt < need_bg:
        tile = rng.choice(six_list)
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tile["boxes"]) < 0.03:
            kept_neg.append({
                "tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial],
                "label": "none", "letter": "N", "kind": "bg_clean_topup",
            })
            cnt += 1

    for i in range(need_emp):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        kept_neg.append({
            "tile_path": tp, "bbox_xyxy": [round(float(v), 2) for v in (x1, y1, x1 + bw, y1 + bh)],
            "label": "none", "letter": "N", "kind": "emp_clean_topup",
        })

    samples.extend(kept_neg)
    rng.shuffle(samples)
    assert len(samples) == 2000

    records: List[Dict[str, Any]] = []
    cls_counts: Dict[str, int] = defaultdict(int)
    for idx, s in enumerate(samples):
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
            "idx": idx, "image_path": str(out_img), "label": s["label"],
            "target_text": s["letter"], "kind": s.get("kind", "denoised"),
        })
        cls_counts[s["label"]] += 1

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {
        "total": len(records),
        "pos": sum(1 for r in records if r["label"] != "none"),
        "neg": sum(1 for r in records if r["label"] == "none"),
        "denoised_pos_used": min(1120, len(denoised_pos)),
        "pos_topup": need_pos,
        "denoised_neg_used": min(880, len(denoised_neg)),
        "neg_topup": need_neg,
        "per_class": dict(cls_counts),
    }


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

    p65 = json.loads(R65_PROTO.read_text(encoding="utf-8"))
    for grp in ("stage1_ckpts", "refiners_r58", "verifiers", "cls6_ckpts", "r64_ver6_ckpts"):
        for k, ckpt in p65[grp].items():
            wp = pathlib.Path(ckpt["weights_file"])
            assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"SHA mismatch {grp}/{k}"

    rec_r62a = json.loads((R62_RAW / "stage1_qwen3_r62_armA_r62_ref384v4_vis_s64_train_receipt.json").read_text(encoding="utf-8"))
    refiner_r62a = rec_r62a["saved_checkpoints"]["step_500"]
    assert sha256_file(pathlib.Path(refiner_r62a["weights_file"])) == refiner_r62a["weights_sha256"]

    cached_files = dict(p65["cached_files"])
    extra_cache = {
        "r65_fast_pools_refined": R65_RAW / "stage1_qwen3_r65_fast_pools_refined.json",
        "r65_all_eval_boxes": R65_CACHE / "r65_all_eval_boxes.json",
        "r65_ver7_kd_scores": R65_RAW / "stage1_qwen3_r65_ver7_kd_scores.json",
        "r65_teacher_soft_targets": R65_RAW / "stage1_qwen3_r65_teacher_soft_targets.json",
    }
    for k, p in extra_cache.items():
        assert p.exists(), f"Missing {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    # Teacher-denoised filtering strictly on zero-leakage training specs
    base_specs = json.loads(pathlib.Path(cached_files["r65_kd_base_specs"]["path"]).read_text(encoding="utf-8"))["specs"]
    tsoft = json.loads(pathlib.Path(cached_files["r65_teacher_soft_targets"]["path"]).read_text(encoding="utf-8"))["targets"]

    denoised_pos: List[Dict[str, Any]] = []
    denoised_neg: List[Dict[str, Any]] = []
    purged_pos, purged_neg = 0, 0
    for s in base_specs:
        probs = tsoft[str(s["spec_idx"])]
        if s["label"] != "none":
            if probs[s["label"]] >= 0.16 and probs["none"] <= 0.62:
                denoised_pos.append(s)
            else:
                purged_pos += 1
        else:
            if probs["none"] >= 0.30:
                denoised_neg.append(s)
            else:
                purged_neg += 1

    img_cache: Dict[str, Image.Image] = {}
    s72_stats = _build_denoised_crops_for_seed(
        72, denoised_pos, denoised_neg, six_tiles, fics_pool, fpic_pool, emp_tiles,
        CACHE_DIR / "crops_train_s72", CACHE_DIR / "crops_train_s72.json", img_cache,
    )
    s73_stats = _build_denoised_crops_for_seed(
        73, denoised_pos, denoised_neg, six_tiles, fics_pool, fpic_pool, emp_tiles,
        CACHE_DIR / "crops_train_s73", CACHE_DIR / "crops_train_s73.json", img_cache,
    )

    proto = {
        "schema_version": "phase1_round66_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "denoise_filter": {
            "raw_pos": len(denoised_pos) + purged_pos, "kept_pos": len(denoised_pos), "purged_pos": purged_pos,
            "raw_neg": len(denoised_neg) + purged_neg, "kept_neg": len(denoised_neg), "purged_neg": purged_neg,
        },
        "crop_params": p65["crop_params"],
        "kd_crop_params": p65["kd_crop_params"],
        "nms_params": p65["nms_params"],
        "stage1_ckpts": p65["stage1_ckpts"],
        "refiners_r58": p65["refiners_r58"],
        "refiner_r62A": refiner_r62a,
        "verifiers": p65["verifiers"],
        "cls6_ckpts": p65["cls6_ckpts"],
        "r64_ver6_ckpts": p65["r64_ver6_ckpts"],
        "arms": {
            "armA_r66_ver384_denoise_s72": {
                "seed": 72, "manifest": str(CACHE_DIR / "crops_train_s72.json"), "stats": s72_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "total_updates": 500, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
            "armB_r66_ver384_denoise_s73": {
                "seed": 73, "manifest": str(CACHE_DIR / "crops_train_s73.json"), "stats": s73_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "total_updates": 500, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
        },
        "fast5_meta": p65["fast5_meta"],
        "med10_meta": p65["med10_meta"],
        "cached_files": cached_files,
        "template_files": p65["template_files"],
    }
    write_json(ART_DIR / "phase1_round66_frozen_protocol.json", proto)
    print(f"R66_PROTOCOL_OK board_overlap=0 purged=({purged_pos},{purged_neg}) s72={s72_stats}", flush=True)


if __name__ == "__main__":
    main()
