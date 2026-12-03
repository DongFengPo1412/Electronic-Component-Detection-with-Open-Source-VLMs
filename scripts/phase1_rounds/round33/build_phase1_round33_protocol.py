"""Phase 1 Round 33 CPU Data Preparation: Spatially Diverse All-6-Class Balanced 256-Sample Schedule."""
from __future__ import annotations

import collections
import copy
import json
import math
import pathlib
import random
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112933
SW_SRC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration32-20261126\software_copy\src")
R28_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts")
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
R6_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\scripts")
R12_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts")
R13_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts")
R17_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts")
R21_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round21-20261129\scripts")
R22_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\scripts")

R19_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\train_schedule_qwen3_r19_mix384_sorted.json")
R21_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_frozen_protocol.json")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")

for _p in (str(SW_SRC), str(R28_SCRIPTS), str(R6_SCRIPTS), str(R12_SCRIPTS), str(R13_SCRIPTS), str(R17_SCRIPTS), str(R21_SCRIPTS), str(R22_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import FORBIDDEN_FICS, SIX_CLASSES, TEST_FICS, TRAIN_FICS, sha256_file, write_json  # noqa: E402
from build_phase1_round13_protocol import norm_box_1000, qwen3_single_prompt, save_resized_crop  # noqa: E402
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from build_phase1_round21_protocol import FORBIDDEN_FPIC_CANON, verify_sorted_native  # noqa: E402
from build_phase1_round22_protocol import HI_11  # noqa: E402
from pcb_vlm.evaluation.final_demo_service import FROZEN_DETECTION_PROMPT  # noqa: E402
from prepare_phase1_round06 import box_strictly_inside, boxes_overlap, parse_fpic_csv  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round33-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round33-20261129")
IMG_DIR = CACHE_DIR / "images"
SCHED_PATH = CACHE_DIR / "train_schedule_qwen3_r33_clean256_all6.json"

for _bid in HI_11:
    _parts = _bid.split("_")
    assert f"{_parts[0]}_{_parts[1].rstrip('fb')}" not in FORBIDDEN_FPIC_CANON
assert "pcb_2f_cc_8" not in HI_11
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


def select_spatial_nms(items: List[Any], k: int, min_dist: float, key_bid, key_win) -> List[Any]:
    sel = []
    for it in items:
        bid = key_bid(it)
        w = key_win(it)
        cx, cy = (w[0] + w[2]) * 0.5, (w[1] + w[3]) * 0.5
        if any(
            key_bid(s) == bid and math.hypot((key_win(s)[0] + key_win(s)[2]) * 0.5 - cx, (key_win(s)[1] + key_win(s)[3]) * 0.5 - cy) < min_dist
            for s in sel
        ):
            continue
        sel.append(it)
        if len(sel) == k:
            break
    return sel


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # 1. fics_six (64) from R22
    r22_ms = [ms for st in json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six = [copy.deepcopy(ms) for ms in r22_ms if ms["source"] == "fics" and ms["category"] == "six"]
    assert len(fics_six) == 64
    for ms in fics_six:
        assert ms["physical_board"] in TRAIN_FICS
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]

    # 2. fics_tgt (32) derived directly from fics_six with all-6-class balance
    fics_tgt_quota = {"capacitor": 6, "resistor": 6, "ic": 6, "transistor": 6, "diode": 5, "inductor": 3}
    fics_by_cls = collections.defaultdict(list)
    for ms in fics_six:
        objs = json.loads(ms["target_text"].replace("```json", "").replace("```", "").strip())
        by_c = collections.defaultdict(list)
        for o in objs:
            by_c[o["label"]].append(o)
        for cls_name, c_objs in by_c.items():
            fics_by_cls[cls_name].append((len(c_objs), ms, c_objs))

    fics_tgt = []
    used_fics_pairs = set()
    for cls_name, q in fics_tgt_quota.items():
        pool = list(fics_by_cls[cls_name])
        rng.shuffle(pool)
        # prefer diverse tiles (not already used for another class if possible) and moderate box counts
        pool.sort(key=lambda x: (x[1]["tile_png_path"] in {u[0] for u in used_fics_pairs}, -min(x[0], 6)))
        picked = pool[:q]
        assert len(picked) == q, f"fics_tgt shortfall for {cls_name}: {len(picked)} < {q}"
        for idx, (_, src_ms, c_objs) in enumerate(picked):
            used_fics_pairs.add((src_ms["tile_png_path"], cls_name))
            objs = sorted(c_objs, key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]))
            tgt_txt = format_qwen3_native(objs)
            verify_sorted_native(tgt_txt, len(objs))
            fics_tgt.append({
                "sample_id": f"r33_fics_tgt_{cls_name}_{idx:02d}",
                "source": "fics", "task": cls_name, "category": "target",
                "physical_board": src_ms["physical_board"],
                "tile_png_path": src_ms["tile_png_path"],
                "tile_sha256": src_ms["tile_sha256"],
                "prompt_text": qwen3_single_prompt(cls_name),
                "target_text": tgt_txt,
            })
    assert len(fics_tgt) == 32

    # 3. fics_emp (32) from R19 clean TRAIN_FICS empty pool
    r19_ms = [ms for st in json.loads(R19_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    r19_fics_emp = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "empty"]
    fics_emp_by_cls = collections.defaultdict(list)
    for ms in r19_fics_emp:
        assert ms["physical_board"] in TRAIN_FICS
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        fics_emp_by_cls[ms["task"]].append(ms)
    fics_emp_quota = {"transistor": 8, "diode": 6, "inductor": 6, "ic": 6, "capacitor": 4, "resistor": 2}
    fics_emp = []
    for cls_name, q in fics_emp_quota.items():
        pool = list(fics_emp_by_cls[cls_name])
        rng.shuffle(pool)
        assert len(pool) >= q, f"fics_emp shortfall for {cls_name}: {len(pool)} < {q}"
        fics_emp.extend(copy.deepcopy(pool[:q]))
    assert len(fics_emp) == 32

    # 4. Scan HI_11 clean FPIC windows (1536 & 1024 -> 768)
    r21_meta = json.loads(R21_PROTO.read_text(encoding="utf-8"))["fpic_fetch_receipt"]
    six_cands = []
    tgt_cands_by_cls = collections.defaultdict(list)
    emp_cands_by_cls = collections.defaultdict(list)

    for bid in HI_11:
        info = r21_meta[bid]
        png_p = pathlib.Path(info["png_path"])
        assert sha256_file(png_p) == info["png_sha256"]
        iw, ih = info["wh"]
        six_boxes, non6_boxes, empty_boxes = parse_fpic_csv(FPIC_SMD_DIR / f"{bid}_smd.csv")
        for crop_sz in (1536, 1024):
            s768 = 768.0 / float(crop_sz)
            for y0 in range(0, ih - crop_sz + 1, 256):
                for x0 in range(0, iw - crop_sz + 1, 256):
                    win = [float(x0), float(y0), float(x0 + crop_sz), float(y0 + crop_sz)]
                    if any(boxes_overlap(eb, win) for eb in empty_boxes) or any(boxes_overlap(nb["bbox_xyxy"], win) for nb in non6_boxes):
                        continue
                    inside6 = [b for b in six_boxes if boxes_overlap(b["bbox_xyxy"], win) and box_strictly_inside(b["bbox_xyxy"], win, margin=4.0)]
                    if not inside6:
                        continue
                    if 3 <= len(inside6) <= 20:
                        sm768 = sum(1 for b in inside6 if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) * s768 < 48.0)
                        labs = {b["label"] for b in inside6}
                        rare = len(labs & {"diode", "transistor", "inductor", "ic"})
                        caps = sum(1 for b in inside6 if b["label"] == "capacitor")
                        six_cands.append((rare, caps >= 4, sm768, len(inside6), bid, crop_sz, [x0, y0, x0 + crop_sz, y0 + crop_sz], inside6))
                        by_c = collections.defaultdict(list)
                        for b in inside6:
                            by_c[b["label"]].append(b)
                        for cls_name, c_boxes in by_c.items():
                            if 1 <= len(c_boxes) <= 12:
                                sm_c = sum(1 for b in c_boxes if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) * s768 < 48.0)
                                tgt_cands_by_cls[cls_name].append((len(c_boxes), sm_c, bid, crop_sz, [x0, y0, x0 + crop_sz, y0 + crop_sz], c_boxes))
                    halo = [win[0] - 16.0, win[1] - 16.0, win[2] + 16.0, win[3] + 16.0]
                    pres = {b["label"] for b in six_boxes if boxes_overlap(b["bbox_xyxy"], halo)}
                    for abs_cls in SIX_CLASSES:
                        if abs_cls not in pres:
                            emp_cands_by_cls[abs_cls].append((len(inside6), bid, crop_sz, [x0, y0, x0 + crop_sz, y0 + crop_sz]))

    # 5. Select fpic_six (64) with spatial NMS min_dist=512
    six_cands.sort(key=lambda x: (-x[0], -int(x[1]), -x[2], -x[3], x[4], x[6][1], x[6][0]))
    sel_six = select_spatial_nms(six_cands, 64, 512.0, lambda x: x[4], lambda x: x[6])
    assert len(sel_six) == 64

    # 6. Select fpic_tgt (32) balanced by class
    fpic_tgt_quota = {"capacitor": 6, "resistor": 6, "ic": 5, "transistor": 5, "diode": 5, "inductor": 5}
    sel_tgt = []
    for cls_name, q in fpic_tgt_quota.items():
        cands = list(tgt_cands_by_cls[cls_name])
        rng.shuffle(cands)
        cands.sort(key=lambda x: (-x[1], -x[0], x[2], x[4][1], x[4][0]))
        picked = select_spatial_nms(cands, q, 256.0, lambda x: x[2], lambda x: x[4])
        if len(picked) < q:
            picked = cands[:q]
        assert len(picked) == q, f"fpic_tgt shortfall for {cls_name}: {len(picked)} < {q}"
        for it in picked:
            sel_tgt.append((cls_name, it[2], it[4], it[5]))
    assert len(sel_tgt) == 32

    # 7. Select fpic_emp (32) balanced by class
    fpic_emp_quota = {"transistor": 6, "diode": 6, "inductor": 5, "ic": 5, "capacitor": 5, "resistor": 5}
    sel_emp = []
    for cls_name, q in fpic_emp_quota.items():
        cands = list(emp_cands_by_cls[cls_name])
        rng.shuffle(cands)
        cands.sort(key=lambda x: (-x[0], x[1], x[3][1], x[3][0]))
        picked = select_spatial_nms(cands, q, 512.0, lambda x: x[1], lambda x: x[3])
        if len(picked) < q:
            picked = select_spatial_nms(cands, q, 256.0, lambda x: x[1], lambda x: x[3])
        if len(picked) < q:
            picked = cands[:q]
        assert len(picked) == q, f"fpic_emp shortfall for {cls_name}: {len(picked)} < {q}"
        for it in picked:
            sel_emp.append((cls_name, it[1], it[3]))
    assert len(sel_emp) == 32

    opened: Dict[str, Image.Image] = {}
    def get_img(bid: str) -> Image.Image:
        if bid not in opened:
            opened[bid] = Image.open(r21_meta[bid]["png_path"]).convert("RGB")
        return opened[bid]

    fpic_six, fpic_tgt, fpic_emp = [], [], []
    tot_b = tot_sm = 0
    for i, (_, _, _, _, bid, csz, win, inside6) in enumerate(sel_six):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r33_fpic_six_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        objs = sorted(
            [{"bbox_2d": norm_box_1000(b["bbox_xyxy"], win), "label": b["label"]} for b in inside6],
            key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
        )
        tot_b += len(objs)
        tot_sm += sum(1 for o in objs if max(o["bbox_2d"][2] - o["bbox_2d"][0], o["bbox_2d"][3] - o["bbox_2d"][1]) * 0.768 < 48.0)
        tgt_txt = format_qwen3_native(objs)
        verify_sorted_native(tgt_txt, len(objs))
        fpic_six.append({
            "sample_id": f"r33_fpic_six_{i:03d}", "source": "fpic", "task": "six_class", "category": "six",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": FROZEN_DETECTION_PROMPT, "target_text": tgt_txt,
        })

    for i, (cls_name, bid, win, c_boxes) in enumerate(sel_tgt):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r33_fpic_tgt_{i:03d}_{bid}_{cls_name}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        objs = sorted(
            [{"bbox_2d": norm_box_1000(b["bbox_xyxy"], win), "label": cls_name} for b in c_boxes],
            key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
        )
        tgt_txt = format_qwen3_native(objs)
        verify_sorted_native(tgt_txt, len(objs))
        fpic_tgt.append({
            "sample_id": f"r33_fpic_tgt_{i:03d}", "source": "fpic", "task": cls_name, "category": "target",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": tgt_txt,
        })

    for i, (cls_name, bid, win) in enumerate(sel_emp):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r33_fpic_emp_{i:03d}_{bid}_{cls_name}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        fpic_emp.append({
            "sample_id": f"r33_fpic_emp_{i:03d}", "source": "fpic", "task": cls_name, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": "```json\n[]\n```",
        })

    # 8. Interleave 128 update steps: [six, tgt] and [six, emp] alternating fics/fpic
    rng.shuffle(fics_six); rng.shuffle(fpic_six)
    rng.shuffle(fics_tgt); rng.shuffle(fpic_tgt)
    rng.shuffle(fics_emp); rng.shuffle(fpic_emp)
    steps = []
    fi_s = fp_s = fi_t = fp_t = fi_e = fp_e = 0
    for u in range(1, 129):
        if u % 4 == 1:
            pair = [fics_six[fi_s], fics_tgt[fi_t]]; fi_s += 1; fi_t += 1
        elif u % 4 == 2:
            pair = [fpic_six[fp_s], fpic_emp[fp_e]]; fp_s += 1; fp_e += 1
        elif u % 4 == 3:
            pair = [fpic_six[fp_s], fpic_tgt[fp_t]]; fp_s += 1; fp_t += 1
        else:
            pair = [fics_six[fi_s], fics_emp[fi_e]]; fi_s += 1; fi_e += 1
        steps.append({"update_step": u, "micro_steps": pair})

    all_ms = [ms for st in steps for ms in st["micro_steps"]]
    assert len(steps) == 128 and len(all_ms) == 256
    cat_counts = collections.Counter(ms["category"] for ms in all_ms)
    assert cat_counts == {"six": 128, "target": 64, "empty": 64}
    tgt_counts = collections.Counter(ms["task"] for ms in all_ms if ms["category"] == "target")
    emp_counts = collections.Counter(ms["task"] for ms in all_ms if ms["category"] == "empty")
    for c in SIX_CLASSES:
        assert tgt_counts[c] >= 8, f"target shortfall for {c}: {tgt_counts[c]}"
        assert emp_counts[c] >= 7, f"empty shortfall for {c}: {emp_counts[c]}"
    for ms in all_ms:
        assert ms["physical_board"] != "pcb_2f_cc_8"
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]

    write_json(SCHED_PATH, {"schema_version": "r33_clean256_all6_v1", "seed": SEED, "steps": steps})
    sched_sha = sha256_file(SCHED_PATH)
    avg_b = round(tot_b / 64.0, 2)
    sm_pct = round(100.0 * tot_sm / float(tot_b), 1)
    proto_obj = {
        "schema_version": "phase1_round33_frozen_protocol_v1",
        "schedule": {
            "path": str(SCHED_PATH), "sha256": sched_sha,
            "updates": len(steps), "micro_steps": len(all_ms),
            "category_counts": dict(cat_counts),
            "target_class_counts": dict(tgt_counts),
            "empty_class_counts": dict(emp_counts),
            "fpic_six_avg_boxes": avg_b, "fpic_six_small_lt48_pct": sm_pct,
        },
        "arms": {
            "armA_r33_all6_ew10": {"empty_loss_weight": 1.0, "pos_loss_weight": 1.0},
            "armB_r33_all6_ew13": {"empty_loss_weight": 1.3, "pos_loss_weight": 1.0},
        },
    }
    write_json(ART_DIR / "phase1_round33_frozen_protocol.json", proto_obj)
    print(f"R33_PROTOCOL_OK fpic_avg_b={avg_b} fpic_sm_pct={sm_pct}% tgt={dict(tgt_counts)} emp={dict(emp_counts)}")


if __name__ == "__main__":
    main()
