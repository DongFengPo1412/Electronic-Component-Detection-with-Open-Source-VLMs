"""Phase 1 Round 67 Protocol: Positive-Denoised + Hard-NearMiss-Preserved Tight-Halo (+2px) Verifier v9."""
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
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R61_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129\r61_mined_ref384_meta.json")
R66_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round66-20261129\phase1_round66_frozen_protocol.json")
R66_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round66-20261129")
R66_RAW = R66_CACHE / "raw"

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round67-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round67-20261129")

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


def _build_v9_crops_for_seed(
    seed: int,
    denoised_pos: List[Dict[str, Any]],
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

    # 1. Positives (1,100 = 55.0%): denoised clean positives (P_teach[y] >= 0.18, none <= 0.58) + clean tight GT top-up
    pos_pool = [dict(x) for x in denoised_pos]
    rng.shuffle(pos_pool)
    samples: List[Dict[str, Any]] = pos_pool[:1100]
    need_pos = 1100 - len(samples)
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

    # 2. Negatives (900 = 45.0%): PRESERVE hard near-misses + mined negatives (strictly max_IoU <= 0.42 vs GT)
    mbg = list(m61["mined_bg"]) + list(m55["mined_hard_bg"])
    mnm_raw = list(m61["mined_nm"]) + list(m55["mined_hard_nm"])
    rng.shuffle(mbg)
    rng.shuffle(mnm_raw)
    mnm_clean = [
        x for x in mnm_raw
        if x["tile_path"] not in six_tiles or _max_iou(x["bbox_xyxy"], six_tiles[x["tile_path"]]["boxes"]) <= 0.42
    ]

    used_mneg: List[Dict[str, Any]] = []
    seen_neg = set()
    for x in mnm_clean[:170] + mbg[:170]:
        if len(used_mneg) >= 320:
            break
        k = (x["tile_path"], round(x["bbox_xyxy"][0], 1), round(x["bbox_xyxy"][1], 1))
        if k not in seen_neg:
            seen_neg.add(k)
            used_mneg.append({
                "tile_path": x["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in x["bbox_xyxy"]],
                "label": "none", "letter": "N", "kind": x.get("kind", "mined_neg"),
            })
    samples.extend(used_mneg)

    rem_neg = 900 - len(used_mneg)
    n_nm = int(round(rem_neg * 0.44))
    n_ov = int(round(rem_neg * 0.24))
    n_half = int(round(rem_neg * 0.16))
    n_bg = int(round(rem_neg * 0.10))
    n_emp = rem_neg - n_nm - n_ov - n_half - n_bg

    # Synthetic clean near-misses (0.20..0.42 IoU)
    cnt = 0
    while cnt < n_nm:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx, cy = 0.5 * (gt_bb[0] + gt_bb[2]), 0.5 * (gt_bb[1] + gt_bb[3])
        sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.80) * bw
        sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.80) * bh
        sc = rng.uniform(0.65, 1.35)
        nw, nh = max(6.0, bw * sc), max(6.0, bh * sc)
        trial = [max(0.0, cx + sx - 0.5 * nw), max(0.0, cy + sy - 0.5 * nh), min(768.0, cx + sx + 0.5 * nw), min(768.0, cy + sy + 0.5 * nh)]
        if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.20 <= _max_iou(trial, tile["boxes"]) <= 0.42:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_nm"})
            cnt += 1

    # Oversized merged 1.8x..3.0x (0.10..0.40 IoU)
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
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_ov"})
            cnt += 1

    # Half-boxes 0.45x..0.65x (0.20..0.42 IoU)
    cnt = 0
    while cnt < n_half:
        tile = rng.choice(six_list)
        if not tile["boxes"]:
            continue
        gt_bb = rng.choice(tile["boxes"])["bbox_xyxy"]
        bw, bh = gt_bb[2] - gt_bb[0], gt_bb[3] - gt_bb[1]
        cx = 0.5 * (gt_bb[0] + gt_bb[2]) + rng.uniform(-0.22, 0.22) * bw
        cy = 0.5 * (gt_bb[1] + gt_bb[3]) + rng.uniform(-0.22, 0.22) * bh
        nw, nh = max(6.0, bw * rng.uniform(0.45, 0.65)), max(6.0, bh * rng.uniform(0.45, 0.65))
        trial = [max(0.0, cx - 0.5 * nw), max(0.0, cy - 0.5 * nh), min(768.0, cx + 0.5 * nw), min(768.0, cy + 0.5 * nh)]
        if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.20 <= _max_iou(trial, tile["boxes"]) <= 0.42:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_half"})
            cnt += 1

    # Pure BG (< 0.05)
    cnt = 0
    while cnt < n_bg:
        tile = rng.choice(six_list)
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        trial = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(trial, tile["boxes"]) < 0.05:
            samples.append({"tile_path": tile["tile_path"], "bbox_xyxy": [round(float(v), 2) for v in trial], "label": "none", "letter": "N", "kind": "syn_bg"})
            cnt += 1

    # Empty tiles
    for i in range(n_emp):
        tp = emp_tiles[i % len(emp_tiles)]
        bw, bh = rng.uniform(16.0, 110.0), rng.uniform(16.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "bbox_xyxy": [round(float(v), 2) for v in (x1, y1, x1 + bw, y1 + bh)], "label": "none", "letter": "N", "kind": "syn_emp"})

    rng.shuffle(samples)
    assert len(samples) == 2000

    records: List[Dict[str, Any]] = []
    cls_counts: Dict[str, int] = defaultdict(int)
    kind_counts: Dict[str, int] = defaultdict(int)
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
            "target_text": s["letter"], "kind": s.get("kind", "v9"),
        })
        cls_counts[s["label"]] += 1
        kind_counts[s.get("kind", "v9")] += 1

    write_json(manifest_path, {"seed": seed, "total": len(records), "records": records})
    return {
        "total": len(records),
        "pos": sum(1 for r in records if r["label"] != "none"),
        "neg": sum(1 for r in records if r["label"] == "none"),
        "mined_neg": len(used_mneg),
        "per_class": dict(cls_counts),
        "per_kind": dict(kind_counts),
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

    p66 = json.loads(R66_PROTO.read_text(encoding="utf-8"))
    for grp in ("stage1_ckpts", "refiners_r58", "verifiers", "cls6_ckpts", "r64_ver6_ckpts"):
        for k, ckpt in p66[grp].items():
            wp = pathlib.Path(ckpt["weights_file"])
            assert wp.exists() and sha256_file(wp) == ckpt["weights_sha256"], f"SHA mismatch {grp}/{k}"

    cached_files = dict(p66["cached_files"])
    extra_cache = {
        "r66_fast5_widesnap_refined": R66_RAW / "stage1_qwen3_r66_fast5_widesnap_refined.json",
        "r66_all_eval_boxes": R66_CACHE / "r66_all_eval_boxes.json",
        "r66_ver8_denoise_scores": R66_RAW / "stage1_qwen3_r66_ver8_denoise_scores.json",
    }
    for k, p in extra_cache.items():
        assert p.exists(), f"Missing {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    for k, info in cached_files.items():
        p = pathlib.Path(info["path"])
        assert p.exists() and sha256_file(p) == info["sha256"], f"Cached SHA mismatch: {k}"

    # Positive-only teacher denoising (P_teach[y] >= 0.18, P_teach[none] <= 0.58)
    base_specs = json.loads(pathlib.Path(cached_files["r65_kd_base_specs"]["path"]).read_text(encoding="utf-8"))["specs"]
    tsoft = json.loads(pathlib.Path(cached_files["r65_teacher_soft_targets"]["path"]).read_text(encoding="utf-8"))["targets"]
    denoised_pos: List[Dict[str, Any]] = []
    purged_pos = 0
    for s in base_specs:
        if s["label"] == "none":
            continue
        probs = tsoft[str(s["spec_idx"])]
        if probs[s["label"]] >= 0.18 and probs["none"] <= 0.58:
            denoised_pos.append(s)
        else:
            purged_pos += 1

    m55 = json.loads(R55_MINED.read_text(encoding="utf-8"))
    m61 = json.loads(R61_MINED.read_text(encoding="utf-8"))
    img_cache: Dict[str, Image.Image] = {}

    s74_stats = _build_v9_crops_for_seed(
        74, denoised_pos, six_tiles, fics_pool, fpic_pool, emp_tiles, m55, m61,
        CACHE_DIR / "crops_train_s74", CACHE_DIR / "crops_train_s74.json", img_cache,
    )
    s75_stats = _build_v9_crops_for_seed(
        75, denoised_pos, six_tiles, fics_pool, fpic_pool, emp_tiles, m55, m61,
        CACHE_DIR / "crops_train_s75", CACHE_DIR / "crops_train_s75.json", img_cache,
    )

    proto = {
        "schema_version": "phase1_round67_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "pos_denoise_stats": {"kept_pos": len(denoised_pos), "purged_pos": purged_pos},
        "crop_params": p66["crop_params"],
        "kd_crop_params": p66["kd_crop_params"],
        "nms_params": p66["nms_params"],
        "stage1_ckpts": p66["stage1_ckpts"],
        "refiners_r58": p66["refiners_r58"],
        "refiner_r62A": p66["refiner_r62A"],
        "verifiers": p66["verifiers"],
        "cls6_ckpts": p66["cls6_ckpts"],
        "r64_ver6_ckpts": p66["r64_ver6_ckpts"],
        "arms": {
            "armA_r67_ver384_cleanpn_s74": {
                "seed": 74, "manifest": str(CACHE_DIR / "crops_train_s74.json"), "stats": s74_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "total_updates": 500, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
            "armB_r67_ver384_cleanpn_s75": {
                "seed": 75, "manifest": str(CACHE_DIR / "crops_train_s75.json"), "stats": s75_stats,
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "total_updates": 500, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 25,
            },
        },
        "fast5_meta": p66["fast5_meta"],
        "med10_meta": p66["med10_meta"],
        "cached_files": cached_files,
        "template_files": p66["template_files"],
    }
    write_json(ART_DIR / "phase1_round67_frozen_protocol.json", proto)
    print(f"R67_PROTOCOL_OK board_overlap=0 kept_pos={len(denoised_pos)} purged_pos={purged_pos} s74={s74_stats['per_kind']}", flush=True)


if __name__ == "__main__":
    main()
