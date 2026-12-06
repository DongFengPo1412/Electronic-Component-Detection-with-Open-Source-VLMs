"""Phase 1 Round 50 Protocol & Dataset Builder: Pure-VLM Stage-2 Joint Coordinate Refiner + Reclassifier."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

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
R49_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round49-20261129\raw")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round50-20261129")


def _rot_box_ccw90_1000(bb: List[int], k: int) -> List[int]:
    x1, y1, x2, y2 = bb
    for _ in range(k % 4):
        x1, y1, x2, y2 = y1, 1000 - x2, y2, 1000 - x1
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def render_refiner_crop(
    rgb: Image.Image,
    cand_bb: List[float],
    gt_bb: Optional[List[float]] = None,
    out_size: int = 256,
    context_scale: float = 2.5,
    min_crop_side: float = 96.0,
    rot_k: int = 0,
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
    rx1 = max(1, min(out_size - 2, int(round((x1 - ix1) * out_size / float(cw)))))
    ry1 = max(1, min(out_size - 2, int(round((y1 - iy1) * out_size / float(ch)))))
    rx2 = max(rx1 + 2, min(out_size - 2, int(round((x2 - ix1) * out_size / float(cw)))))
    ry2 = max(ry1 + 2, min(out_size - 2, int(round((y2 - iy1) * out_size / float(ch)))))
    ImageDraw.Draw(resized).rectangle([rx1, ry1, rx2, ry2], outline=(255, 32, 32), width=2)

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


def _run_rot_unit_test() -> None:
    base = Image.new("RGB", (256, 256), (0, 0, 0))
    ImageDraw.Draw(base).rectangle([40, 80, 140, 130], fill=(255, 255, 255))
    bb0 = [int(round(40 * 1000 / 256)), int(round(80 * 1000 / 256)), int(round(140 * 1000 / 256)), int(round(130 * 1000 / 256))]
    for k in (0, 1, 2, 3):
        im = base.copy()
        for _ in range(k):
            im = im.transpose(Image.Transpose.ROTATE_90)
        pred = [float(v) for v in _rot_box_ccw90_1000(bb0, k)]
        px_bbox = im.getbbox()
        assert px_bbox is not None
        actual = [px_bbox[0] * 1000 / 256, px_bbox[1] * 1000 / 256, px_bbox[2] * 1000 / 256, px_bbox[3] * 1000 / 256]
        assert _iou(pred, actual) >= 0.95, f"Rot test failed k={k}: pred={pred} actual={actual}"


def _max_iou(bb: List[float], gt_boxes: List[Dict[str, Any]]) -> float:
    return max((_iou(bb, g["bbox_xyxy"]) for g in gt_boxes), default=0.0)


def _build_arm_dataset(
    seed: int,
    crops_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    six_tiles: Dict[str, Dict[str, Any]],
    emp_tiles: List[str],
    img_cache: Dict[str, Image.Image],
) -> None:
    crops_dir.mkdir(parents=True, exist_ok=True)
    by_cls: Dict[str, List[Tuple[str, List[float]]]] = defaultdict(list)
    for tp, info in six_tiles.items():
        for b in info["boxes"]:
            by_cls[b["label"]].append((tp, b["bbox_xyxy"]))

    rng = random.Random(seed)
    pos_quotas = {"capacitor": 300, "resistor": 300, "ic": 110, "transistor": 70, "inductor": 65, "diode": 55}
    samples: List[Dict[str, Any]] = []

    for cls_name, quota in pos_quotas.items():
        pool = by_cls[cls_name]
        for i in range(quota):
            tp, gt_bb = pool[(i + seed) % len(pool)]
            x1, y1, x2, y2 = gt_bb
            bw, bh = x2 - x1, y2 - y1
            hard = (i % 2 == 1)
            cand = list(gt_bb)
            for _ in range(30):
                if not hard:
                    dx1, dy1 = rng.uniform(-0.10, 0.10) * bw, rng.uniform(-0.10, 0.10) * bh
                    dx2, dy2 = rng.uniform(-0.10, 0.10) * bw, rng.uniform(-0.10, 0.10) * bh
                    trial = [max(0.0, x1 + dx1), max(0.0, y1 + dy1), min(768.0, x2 + dx2), min(768.0, y2 + dy2)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and _iou(trial, gt_bb) >= 0.60:
                        cand = trial
                        break
                else:
                    sx = rng.uniform(-0.45, 0.45) * bw
                    sy = rng.uniform(-0.45, 0.45) * bh
                    scw = rng.uniform(0.68, 1.38)
                    sch = rng.uniform(0.68, 1.38)
                    cx, cy = 0.5 * (x1 + x2) + sx, 0.5 * (y1 + y2) + sy
                    trial = [max(0.0, cx - 0.5 * bw * scw), max(0.0, cy - 0.5 * bh * sch), min(768.0, cx + 0.5 * bw * scw), min(768.0, cy + 0.5 * bh * sch)]
                    if trial[2] - trial[0] >= 6.0 and trial[3] - trial[1] >= 6.0 and 0.25 <= _iou(trial, gt_bb) <= 0.60:
                        cand = trial
                        break
            samples.append({"tile_path": tp, "cand_bb": cand, "gt_bb": gt_bb, "label": cls_name, "rot_k": rng.randint(0, 3)})

    six_list = list(six_tiles.values())
    bg_cnt = 0
    while bg_cnt < 280:
        tinfo = six_list[rng.randrange(len(six_list))]
        bw, bh = rng.uniform(22.0, 110.0), rng.uniform(22.0, 110.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        cand = [x1, y1, x1 + bw, y1 + bh]
        if _max_iou(cand, tinfo["boxes"]) < 0.05:
            samples.append({"tile_path": tinfo["tile_path"], "cand_bb": cand, "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})
            bg_cnt += 1

    for i in range(140):
        tp = emp_tiles[(i + seed) % len(emp_tiles)]
        bw, bh = rng.uniform(22.0, 120.0), rng.uniform(22.0, 120.0)
        x1, y1 = rng.uniform(8.0, 760.0 - bw), rng.uniform(8.0, 760.0 - bh)
        samples.append({"tile_path": tp, "cand_bb": [x1, y1, x1 + bw, y1 + bh], "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})

    all_gt_flat = [(tp, b["bbox_xyxy"]) for tp, info in six_tiles.items() for b in info["boxes"]]
    far_cnt = 0
    while far_cnt < 180:
        tp, gt_bb = all_gt_flat[rng.randrange(len(all_gt_flat))]
        x1, y1, x2, y2 = gt_bb
        bw, bh = x2 - x1, y2 - y1
        sx = rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 0.95) * bw
        sy = rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 0.95) * bh
        trial = [max(0.0, x1 + sx), max(0.0, y1 + sy), min(768.0, x2 + sx), min(768.0, y2 + sy)]
        if trial[2] - trial[0] >= 8.0 and trial[3] - trial[1] >= 8.0 and 0.05 <= _max_iou(trial, six_tiles[tp]["boxes"]) <= 0.18:
            samples.append({"tile_path": tp, "cand_bb": trial, "gt_bb": None, "label": "none", "rot_k": rng.randint(0, 3)})
            far_cnt += 1

    rng.shuffle(samples)
    assert len(samples) == 1500

    records: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        tp = s["tile_path"]
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        crop, _, gt_1000 = render_refiner_crop(img_cache[tp], s["cand_bb"], s["gt_bb"], out_size=256, context_scale=2.5, min_crop_side=96.0, rot_k=s["rot_k"])
        if s["label"] == "none":
            target_text = json.dumps({"label": "none"})
        else:
            assert gt_1000 is not None
            gt_1000 = [max(0, min(1000, gt_1000[0])), max(0, min(1000, gt_1000[1])), max(0, min(1000, gt_1000[2])), max(0, min(1000, gt_1000[3]))]
            assert gt_1000[2] > gt_1000[0] and gt_1000[3] > gt_1000[1]
            target_text = json.dumps({"label": s["label"], "bbox_2d": gt_1000})
        crop_p = crops_dir / f"crop_{idx:04d}.png"
        crop.save(crop_p)
        records.append({"idx": idx, "crop_path": str(crop_p), "label": s["label"], "target_text": target_text})

    write_json(manifest_path, {"seed": seed, "records": records})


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

    img_cache: Dict[str, Image.Image] = {}
    _build_arm_dataset(50, CACHE_DIR / "crops_s50", CACHE_DIR / "crops_train_s50.json", six_tiles, emp_tiles, img_cache)
    _build_arm_dataset(51, CACHE_DIR / "crops_s51", CACHE_DIR / "crops_train_s51.json", six_tiles, emp_tiles, img_cache)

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

    r49_verifiers = {}
    for arm in ("armA_r49_cropver_llm", "armB_r49_cropver_vis_llm"):
        rp = R49_RAW / f"stage1_qwen3_r49_{arm}_train_receipt.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        ck = rec["saved_checkpoints"]["step_300"]
        assert sha256_file(pathlib.Path(ck["weights_file"])) == ck["weights_sha256"]
        r49_verifiers[arm] = {"dir": ck["dir"], "weights_file": ck["weights_file"], "weights_sha256": ck["weights_sha256"]}

    vis_all_target = r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
    proto_obj = {
        "schema_version": "phase1_round50_frozen_protocol_v1",
        "unmerged_peft": True,
        "rot_utest": "PASS",
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "crop_params": {"out_size": 256, "context_scale": 2.5, "min_crop_side": 96.0},
        "arms": {
            "armA_r50_refiner_vis_s50": {
                "seed": 50, "manifest": str(CACHE_DIR / "crops_train_s50.json"),
                "target_modules": vis_all_target, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 20,
            },
            "armB_r50_refiner_vis_s51": {
                "seed": 51, "manifest": str(CACHE_DIR / "crops_train_s51.json"),
                "target_modules": vis_all_target, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 20,
            },
        },
        "r49_verifiers": r49_verifiers,
        "stage1_files": stage1_files,
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "ref_agree_iou": 0.30},
    }
    write_json(ART_DIR / "phase1_round50_frozen_protocol.json", proto_obj)
    print(f"R50_PROTOCOL_OK rot_utest=PASS crops_per_arm=1500 stage1_files={len(stage1_files)}")


if __name__ == "__main__":
    main()
