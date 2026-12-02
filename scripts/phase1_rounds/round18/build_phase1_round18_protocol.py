"""Phase 1 Round 18 CPU Data Preparation: 384-Sample Native-Format 50/50 Mix & 4-Suite Eval Inputs."""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
from typing import Any, Dict, List, Set, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112918
SW_SRC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration32-20261126\software_copy\src")
R28_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts")
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
R6_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\scripts")
R12_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts")
R13_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts")
R17_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts")

R17_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\train_schedule_qwen3_r17_mix256_native_fmt.json")
R15_RAW_FPIC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round15-20261129\raw_fpic")
R15_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round15-20261129\phase1_round15_frozen_protocol.json")

R4_INPUTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\qwen3_r4_inputs_only.json")
R5_INPUTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\qwen3_r5_regression_inputs_only.json")
R6_INPUTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\qwen3_r6_blind_inputs_only.json")
R13_NAT6_INPUTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\qwen3_r13_nat6_inputs_only.json")

for _p in (str(SW_SRC), str(R28_SCRIPTS), str(R6_SCRIPTS), str(R12_SCRIPTS), str(R13_SCRIPTS), str(R17_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import (  # noqa: E402
    FORBIDDEN_FICS,
    R17_AUDIT_PATH,
    SIX_CLASSES,
    TEST_FICS,
    TRAIN_FICS,
    parse_fics_csv_boxes,
    sha256_file,
    write_json,
)
from build_phase1_round13_protocol import (  # noqa: E402
    crop_complete_and_ignore,
    halo_absent_classes,
    norm_box_1000,
    qwen3_single_prompt,
    save_resized_crop,
)
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from pcb_vlm.evaluation.final_demo_service import FROZEN_DETECTION_PROMPT  # noqa: E402
from prepare_phase1_round06 import box_strictly_inside, boxes_overlap, parse_fpic_csv  # noqa: E402
from vlm_eval_worker import parse_boxes_from_text  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round18-20261129")
IMG_DIR = CACHE_DIR / "images"

TRAIN_FPIC = ["pcb_2f_cc_8", "pcb_8f_cc_10", "pcb_18f_cc_12", "pcb_20f_cc_17", "pcb_49f_cc_26", "pcb_90f_cc_34"]
FORBIDDEN_FPIC = {"pcb_4f_cc_10", "pcb_32f_cc_12", "pcb_33f_cc_11", "pcb_44f_cc_16", "pcb_21f_cc_12", "pcb_48f_cc_26", "pcb_64f_cc_32"}
assert set(TRAIN_FPIC).isdisjoint(FORBIDDEN_FPIC)
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


def verify_native_target(target_text: str, expected_labels: List[str]) -> None:
    if not expected_labels:
        assert target_text == "[]"
        return
    parsed, status, _ = parse_boxes_from_text(target_text, 768, 768, mode="json")
    assert status == "ok" and len(parsed) == len(expected_labels), f"Parse mismatch: {status} {len(parsed)} vs {len(expected_labels)}"
    assert [p["label"] for p in parsed] == expected_labels


def pick_balanced(cands: List[Any], n: int, key_idx: int, rng: random.Random) -> List[Any]:
    by_b = collections.defaultdict(list)
    for item in cands:
        by_b[item[key_idx]].append(item)
    for k in by_b:
        rng.shuffle(by_b[k])
    out = []
    keys = sorted(by_b.keys())
    while len(out) < n:
        prog = False
        for k in keys:
            if by_b[k] and len(out) < n:
                out.append(by_b[k].pop(0))
                prog = True
        if not prog:
            break
    return out


def build_new_fics_samples(rng: random.Random, used_shas: Set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    r17_audit = json.loads(R17_AUDIT_PATH.read_text(encoding="utf-8"))
    boards_by_phys: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for b in r17_audit["boards"]:
        phys = b["physical_board"]
        if phys in TRAIN_FICS:
            assert phys not in FORBIDDEN_FICS and phys not in TEST_FICS
            cp = pathlib.Path(b["csv_path"])
            dslr_dir = cp.parent.parent
            img_p = next(p for p in dslr_dir.rglob(f"{b['board_side_id']}.*") if p.suffix.lower() in (".tif", ".tiff", ".png"))
            bd = dict(b)
            bd["image_path"] = str(img_p)
            boards_by_phys[phys].append(bd)

    six_cands, tgt_cands, emp_cands = [], [], []
    for phys in sorted(TRAIN_FICS):
        for b in sorted(boards_by_phys[phys], key=lambda x: x["board_side_id"]):
            boxes = parse_fics_csv_boxes(pathlib.Path(b["csv_path"]))
            iw, ih = int(b["image_wh"][0]), int(b["image_wh"][1])
            rx0, ry0, rx1, ry1 = b["roi_bbox_half_open"]
            fov = 1024
            step = 384
            for y0 in range(max(0, int(ry0)), max(1, min(ih - fov, int(ry1) - fov) + 1), step):
                for x0 in range(max(0, int(rx0)), max(1, min(iw - fov, int(rx1) - fov) + 1), step):
                    win = [float(x0), float(y0), float(x0 + fov), float(y0 + fov)]
                    comp, _ = crop_complete_and_ignore(boxes, win, margin=6.0)
                    if 2 <= len(comp) <= 20:
                        sm768 = sum(1 for bx in comp if max(bx["bbox_xyxy"][2] - bx["bbox_xyxy"][0], bx["bbox_xyxy"][3] - bx["bbox_xyxy"][1]) * 0.75 < 48.0)
                        six_cands.append((sm768, len({bx["label"] for bx in comp}), phys, b["image_path"], [x0, y0, x0 + fov, y0 + fov], comp))
                        by_cls = collections.defaultdict(list)
                        for bx in comp:
                            by_cls[bx["label"]].append(bx)
                        for cls_name, c_boxes in by_cls.items():
                            if 1 <= len(c_boxes) <= 12:
                                tgt_cands.append((phys, b["image_path"], [x0, y0, x0 + fov, y0 + fov], cls_name, c_boxes))
                    abs_cls = halo_absent_classes(boxes, win, halo_px=16.0)
                    if abs_cls and comp:
                        emp_cands.append((phys, b["image_path"], [x0, y0, x0 + fov, y0 + fov], abs_cls[(x0 + y0) % len(abs_cls)]))

    six_cands.sort(key=lambda x: (-x[0], -x[1], x[2], x[4][1], x[4][0]))
    top_six = []
    by_p = collections.Counter()
    for item in six_cands:
        if by_p[item[2]] < 24:
            top_six.append(item)
            by_p[item[2]] += 1
    sel_six = pick_balanced(top_six, 48, 2, rng)
    sel_tgt = pick_balanced(tgt_cands, 24, 0, rng)
    sel_emp = pick_balanced(emp_cands, 24, 0, rng)

    opened: Dict[str, Image.Image] = {}
    def get_img(p: str) -> Image.Image:
        if p not in opened:
            opened[p] = Image.open(p).convert("RGB")
        return opened[p]

    out_six, out_tgt, out_emp = [], [], []
    for i, (_, _, phys, img_p, win, comp) in enumerate(sel_six):
        if len(out_six) >= 32:
            break
        tp = IMG_DIR / "qwen3_fics_768" / f"r18_fics_six_{len(out_six):03d}_{phys}.png"
        tsha = save_resized_crop(get_img(img_p), win, 768, tp)
        if tsha in used_shas:
            tp.unlink(missing_ok=True)
            continue
        used_shas.add(tsha)
        bn = [(norm_box_1000(bx["bbox_xyxy"], win), bx["label"]) for bx in comp]
        objs = [{"bbox_2d": bb, "label": lb} for bb, lb in bn]
        tgt_txt = format_qwen3_native(objs)
        verify_native_target(tgt_txt, [o["label"] for o in objs])
        out_six.append({
            "sample_id": f"r18_fics_six_{len(out_six):03d}", "source": "fics", "task": "six_class", "category": "six",
            "physical_board": phys, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": FROZEN_DETECTION_PROMPT, "target_text": tgt_txt,
        })

    for i, (phys, img_p, win, cls_name, c_boxes) in enumerate(sel_tgt):
        if len(out_tgt) >= 16:
            break
        tp = IMG_DIR / "qwen3_fics_768" / f"r18_fics_tgt_{len(out_tgt):03d}_{phys}.png"
        tsha = save_resized_crop(get_img(img_p), win, 768, tp)
        if tsha in used_shas:
            tp.unlink(missing_ok=True)
            continue
        used_shas.add(tsha)
        bn = [(norm_box_1000(bx["bbox_xyxy"], win), cls_name) for bx in c_boxes]
        objs = [{"bbox_2d": bb, "label": lb} for bb, lb in bn]
        tgt_txt = format_qwen3_native(objs)
        verify_native_target(tgt_txt, [o["label"] for o in objs])
        out_tgt.append({
            "sample_id": f"r18_fics_tgt_{len(out_tgt):03d}", "source": "fics", "task": cls_name, "category": "target",
            "physical_board": phys, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": tgt_txt,
        })

    for i, (phys, img_p, win, abs_cls) in enumerate(sel_emp):
        if len(out_emp) >= 16:
            break
        tp = IMG_DIR / "qwen3_fics_768" / f"r18_fics_emp_{len(out_emp):03d}_{phys}.png"
        tsha = save_resized_crop(get_img(img_p), win, 768, tp)
        if tsha in used_shas:
            tp.unlink(missing_ok=True)
            continue
        used_shas.add(tsha)
        out_emp.append({
            "sample_id": f"r18_fics_emp_{len(out_emp):03d}", "source": "fics", "task": abs_cls, "category": "empty",
            "physical_board": phys, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })

    for im in opened.values():
        im.close()
    assert len(out_six) == 32 and len(out_tgt) == 16 and len(out_emp) == 16, f"FICS counts: {len(out_six)}, {len(out_tgt)}, {len(out_emp)}"
    return out_six, out_tgt, out_emp


def build_new_fpic_samples(rng: random.Random, used_shas: Set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    r15_meta = json.loads(R15_PROTO.read_text(encoding="utf-8"))["fpic_fetch_receipt"]
    six_cands, tgt_cands, emp_cands = [], [], []
    for bid in TRAIN_FPIC:
        info = r15_meta[bid]
        png_p = R15_RAW_FPIC / f"{bid}.png"
        assert sha256_file(png_p) == info["png_sha256"]
        iw, ih = info["wh"]
        six_boxes, non6_boxes, empty_boxes = parse_fpic_csv(FPIC_SMD_DIR / f"{bid}_smd.csv")
        crop_sz = 1536 if min(iw, ih) >= 4000 else (1024 if min(iw, ih) >= 1400 else 768)
        stride = 256
        scale_768 = 768.0 / float(crop_sz)
        for y0 in range(0, ih - crop_sz + 1, stride):
            for x0 in range(0, iw - crop_sz + 1, stride):
                win = [float(x0), float(y0), float(x0 + crop_sz), float(y0 + crop_sz)]
                if any(boxes_overlap(eb, win) for eb in empty_boxes):
                    continue
                if any(boxes_overlap(nb["bbox_xyxy"], win) for nb in non6_boxes):
                    continue
                inside6 = [b for b in six_boxes if boxes_overlap(b["bbox_xyxy"], win) and box_strictly_inside(b["bbox_xyxy"], win, margin=4.0)]
                if 1 <= len(inside6) <= 20:
                    sm768 = sum(1 for b in inside6 if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) * scale_768 < 48.0)
                    six_cands.append((sm768, len({b["label"] for b in inside6}), bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], inside6))
                    by_cls = collections.defaultdict(list)
                    for b in inside6:
                        by_cls[b["label"]].append(b)
                    for cls_name, c_boxes in by_cls.items():
                        tgt_cands.append((bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], cls_name, c_boxes))
                halo = [win[0] - 16.0, win[1] - 16.0, win[2] + 16.0, win[3] + 16.0]
                pres = {b["label"] for b in six_boxes if boxes_overlap(b["bbox_xyxy"], halo)}
                abs_cls = [c for c in SIX_CLASSES if c not in pres]
                if abs_cls and inside6:
                    emp_cands.append((bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], abs_cls[(x0 + y0) % len(abs_cls)]))

    six_cands.sort(key=lambda x: (-x[0], -x[1], x[2], x[3][1], x[3][0]))
    top_six = []
    by_b = collections.Counter()
    for item in six_cands:
        if by_b[item[2]] < 40:
            top_six.append(item)
            by_b[item[2]] += 1
    sel_six = pick_balanced(top_six, 72, 2, rng)
    sel_tgt = pick_balanced(tgt_cands, 48, 0, rng)
    sel_emp = pick_balanced(emp_cands, 48, 0, rng)

    opened: Dict[str, Image.Image] = {}
    def get_img(bid: str) -> Image.Image:
        if bid not in opened:
            opened[bid] = Image.open(R15_RAW_FPIC / f"{bid}.png").convert("RGB")
        return opened[bid]

    out_six, out_tgt, out_emp = [], [], []
    for _, _, bid, win, inside6 in sel_six:
        if len(out_six) >= 32:
            break
        tp = IMG_DIR / "qwen3_fpic_768" / f"r18_fpic_six_{len(out_six):03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        if tsha in used_shas:
            tp.unlink(missing_ok=True)
            continue
        used_shas.add(tsha)
        bn = [(norm_box_1000(b["bbox_xyxy"], win), b["label"]) for b in inside6]
        objs = [{"bbox_2d": bb, "label": lb} for bb, lb in bn]
        tgt_txt = format_qwen3_native(objs)
        verify_native_target(tgt_txt, [o["label"] for o in objs])
        out_six.append({
            "sample_id": f"r18_fpic_six_{len(out_six):03d}", "source": "fpic", "task": "six_class", "category": "six",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": FROZEN_DETECTION_PROMPT, "target_text": tgt_txt,
        })

    for bid, win, cls_name, c_boxes in sel_tgt:
        if len(out_tgt) >= 16:
            break
        tp = IMG_DIR / "qwen3_fpic_768" / f"r18_fpic_tgt_{len(out_tgt):03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        if tsha in used_shas:
            tp.unlink(missing_ok=True)
            continue
        used_shas.add(tsha)
        bn = [(norm_box_1000(b["bbox_xyxy"], win), cls_name) for b in c_boxes]
        objs = [{"bbox_2d": bb, "label": lb} for bb, lb in bn]
        tgt_txt = format_qwen3_native(objs)
        verify_native_target(tgt_txt, [o["label"] for o in objs])
        out_tgt.append({
            "sample_id": f"r18_fpic_tgt_{len(out_tgt):03d}", "source": "fpic", "task": cls_name, "category": "target",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": tgt_txt,
        })

    for bid, win, abs_cls in sel_emp:
        if len(out_emp) >= 16:
            break
        tp = IMG_DIR / "qwen3_fpic_768" / f"r18_fpic_emp_{len(out_emp):03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        if tsha in used_shas:
            tp.unlink(missing_ok=True)
            continue
        used_shas.add(tsha)
        out_emp.append({
            "sample_id": f"r18_fpic_emp_{len(out_emp):03d}", "source": "fpic", "task": abs_cls, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })

    for im in opened.values():
        im.close()
    assert len(out_six) == 32 and len(out_tgt) == 16 and len(out_emp) == 16, f"FPIC counts: {len(out_six)}, {len(out_tgt)}, {len(out_emp)}"
    return out_six, out_tgt, out_emp


def build_eval_inputs() -> Tuple[pathlib.Path, pathlib.Path]:
    nat6_ids = {c["case_id"] for c in json.loads(R13_NAT6_INPUTS.read_text(encoding="utf-8"))["cases_768"]}
    r5_cases = json.loads(R5_INPUTS.read_text(encoding="utf-8"))["cases_768"]
    r6_cases = json.loads(R6_INPUTS.read_text(encoding="utf-8"))["cases_768"]
    fpic_extra6 = [c for c in (r5_cases + r6_cases) if c["case_id"] not in nat6_ids]
    assert len(fpic_extra6) == 18, f"Expected 18 fpic_extra6 cases, got {len(fpic_extra6)}"
    for c in fpic_extra6:
        assert sha256_file(pathlib.Path(c["image_path"])) == c["image_sha256"]
    fpic_extra6_p = CACHE_DIR / "qwen3_r18_fpic_extra6_inputs_only.json"
    write_json(fpic_extra6_p, {"schema": "phase1_round18_qwen3_fpic_extra6_v1", "gt_included": False, "cases_768": fpic_extra6})

    r4_cases = json.loads(R4_INPUTS.read_text(encoding="utf-8"))["cases"]
    phone2 = [c for c in r4_cases if "phone" in c["case_id"].lower()]
    assert len(phone2) == 6, f"Expected 6 phone2 cases, got {len(phone2)}"
    for c in phone2:
        assert sha256_file(pathlib.Path(c["image_path"])) == c["image_sha256"]
    phone2_p = CACHE_DIR / "qwen3_r18_phone2_inputs_only.json"
    write_json(phone2_p, {"schema": "phase1_round18_qwen3_phone2_v1", "gt_included": False, "cases": phone2})
    return fpic_extra6_p, phone2_p


def main() -> None:
    rng = random.Random(SEED)
    r17 = json.loads(R17_SCHED.read_text(encoding="utf-8"))
    r17_ms = [ms for st in r17["steps"] for ms in st["micro_steps"]]
    used_shas: Set[str] = set()
    for ms in r17_ms:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        used_shas.add(ms["tile_sha256"])

    fics_six_17 = [ms for ms in r17_ms if ms["source"] == "fics" and ms["category"] == "six"]
    fics_tgt_17 = [ms for ms in r17_ms if ms["source"] == "fics" and ms["category"] == "target"]
    fics_emp_17 = [ms for ms in r17_ms if ms["source"] == "fics" and ms["category"] == "empty"]
    fpic_six_17 = [ms for ms in r17_ms if ms["source"] == "fpic" and ms["category"] == "six"]
    fpic_tgt_17 = [ms for ms in r17_ms if ms["source"] == "fpic" and ms["category"] == "target"]
    fpic_emp_17 = [ms for ms in r17_ms if ms["source"] == "fpic" and ms["category"] == "empty"]

    fics_six_new, fics_tgt_new, fics_emp_new = build_new_fics_samples(rng, used_shas)
    fpic_six_new, fpic_tgt_new, fpic_emp_new = build_new_fpic_samples(rng, used_shas)

    fics_six = fics_six_17 + fics_six_new
    fics_tgt = fics_tgt_17 + fics_tgt_new
    fics_emp = fics_emp_17 + fics_emp_new
    fpic_six = fpic_six_17 + fpic_six_new
    fpic_tgt = fpic_tgt_17 + fpic_tgt_new
    fpic_emp = fpic_emp_17 + fpic_emp_new
    assert all(len(x) == 96 for x in (fics_six, fpic_six))
    assert all(len(x) == 48 for x in (fics_tgt, fics_emp, fpic_tgt, fpic_emp))

    steps = []
    for k in range(48):
        steps.append({"update_step": 4 * k + 1, "micro_steps": [fics_six[2 * k], fpic_tgt[k]]})
        steps.append({"update_step": 4 * k + 2, "micro_steps": [fpic_six[2 * k], fics_emp[k]]})
        steps.append({"update_step": 4 * k + 3, "micro_steps": [fics_six[2 * k + 1], fpic_emp[k]]})
        steps.append({"update_step": 4 * k + 4, "micro_steps": [fpic_six[2 * k + 1], fics_tgt[k]]})
    assert len(steps) == 192

    sched_p = CACHE_DIR / "train_schedule_qwen3_r18_mix384_native.json"
    write_json(sched_p, {"schema": "phase1_round18_qwen3_mix384_native_v1", "steps": steps})
    fpic_extra6_p, phone2_p = build_eval_inputs()

    proto = {
        "schema_version": "phase1_round18_frozen_protocol_v1",
        "seed": SEED,
        "train_fics_boards": sorted(TRAIN_FICS),
        "train_fpic_boards": TRAIN_FPIC,
        "blind_holdouts_untouched": sorted(FORBIDDEN_FICS) + sorted(FORBIDDEN_FPIC),
        "total_updates": 192,
        "samples": 384,
        "fics_samples": 192,
        "fpic_samples": 192,
        "peak_lr": 1.5e-5,
        "min_lr": 2e-6,
        "warmup": 10,
        "schedule": {"path": str(sched_p), "sha256": sha256_file(sched_p)},
        "eval_inputs": {
            "fpic_extra6": {"path": str(fpic_extra6_p), "sha256": sha256_file(fpic_extra6_p), "cases": 18},
            "phone2": {"path": str(phone2_p), "sha256": sha256_file(phone2_p), "cases": 6},
        },
    }
    write_json(ART_DIR / "phase1_round18_frozen_protocol.json", proto)
    print(f"R18_PROTOCOL_OK updates=192 samples=384 fics=192 fpic=192 extra6=18 phone2=6")


if __name__ == "__main__":
    main()
