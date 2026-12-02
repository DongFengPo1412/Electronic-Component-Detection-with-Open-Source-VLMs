"""Phase 1 Round 21 CPU Data Preparation: Clean 16-Board FPIC Diversity Scaling (Purging pcb_2/s10)."""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112921
SW_SRC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration32-20261126\software_copy\src")
R28_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts")
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
R6_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\scripts")
R12_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts")
R13_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts")
R15_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round15-20261129\scripts")
R17_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts")

R15_RAW_FPIC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round15-20261129\raw_fpic")
R15_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round15-20261129\phase1_round15_frozen_protocol.json")
R19_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\train_schedule_qwen3_r19_mix384_sorted.json")

for _p in (str(SW_SRC), str(R28_SCRIPTS), str(R6_SCRIPTS), str(R12_SCRIPTS), str(R13_SCRIPTS), str(R15_SCRIPTS), str(R17_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import FORBIDDEN_FICS, SIX_CLASSES, TEST_FICS, TRAIN_FICS, sha256_file, write_json  # noqa: E402
from build_phase1_round13_protocol import norm_box_1000, qwen3_single_prompt, save_resized_crop  # noqa: E402
from build_phase1_round15_protocol import fetch_fpic_to_dir  # noqa: E402
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from pcb_vlm.evaluation.final_demo_service import FROZEN_DETECTION_PROMPT  # noqa: E402
from prepare_phase1_round06 import box_strictly_inside, boxes_overlap, parse_fpic_csv  # noqa: E402
from vlm_eval_worker import parse_boxes_from_text  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round21-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129")
RAW_FPIC_DIR = CACHE_DIR / "raw_fpic"
IMG_DIR = CACHE_DIR / "images"

R15_CLEAN_5 = ["pcb_8f_cc_10", "pcb_18f_cc_12", "pcb_20f_cc_17", "pcb_49f_cc_26", "pcb_90f_cc_34"]
NEW_11_FPIC = [
    "pcb_83f_cc_34", "pcb_87f_cc_33", "pcb_98f_cc_33", "pcb_19f_cc_12", "pcb_1f_cc_10",
    "pcb_36f_cc_11", "pcb_22f_cc_11", "pcb_40f_cc_21", "pcb_43f_cc_14", "pcb_23f_cc_12", "pcb_50f_cc_26",
]
TRAIN_FPIC_16 = R15_CLEAN_5 + NEW_11_FPIC
FORBIDDEN_FPIC_CANON = {
    "pcb_2", "pcb_3", "pcb_4", "pcb_7", "pcb_9", "pcb_21", "pcb_32", "pcb_33",
    "pcb_34", "pcb_39", "pcb_44", "pcb_48", "pcb_64", "pcb_97", "pcb_100", "pcb_105",
}
for _bid in TRAIN_FPIC_16:
    _parts = _bid.split("_")
    _canon = f"{_parts[0]}_{_parts[1].rstrip('fb')}"
    assert _canon not in FORBIDDEN_FPIC_CANON, f"Forbidden FPIC family leaked: {_bid}"
assert "pcb_2f_cc_8" not in TRAIN_FPIC_16
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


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


def verify_sorted_native(target_text: str, expected_count: int) -> None:
    parsed, status, _ = parse_boxes_from_text(target_text, 768, 768, mode="json")
    assert status == "ok" and len(parsed) == expected_count
    lines = [ln for ln in target_text.strip().splitlines()][1:-1]
    objs = json.loads("\n".join(lines))
    keys = [(o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2]) for o in objs]
    assert keys == sorted(keys), "Unsorted boxes detected"


def main() -> None:
    rng = random.Random(SEED)
    r15_meta = json.loads(R15_PROTO.read_text(encoding="utf-8"))["fpic_fetch_receipt"]
    board_meta: Dict[str, Dict[str, Any]] = {}
    for bid in R15_CLEAN_5:
        info = r15_meta[bid]
        png_p = R15_RAW_FPIC / f"{bid}.png"
        assert sha256_file(png_p) == info["png_sha256"]
        board_meta[bid] = {**info, "png_path": str(png_p)}

    fetched = fetch_fpic_to_dir(NEW_11_FPIC, RAW_FPIC_DIR)
    assert len(fetched) == 11, f"Expected 11 fetched boards, got {len(fetched)}"
    board_meta.update(fetched)

    six_cands, tgt_cands, emp_cands = [], [], []
    for bid in TRAIN_FPIC_16:
        info = board_meta[bid]
        iw, ih = info["wh"]
        six_boxes, non6_boxes, empty_boxes = parse_fpic_csv(FPIC_SMD_DIR / f"{bid}_smd.csv")
        best_pack = ([], [], [])
        for crop_sz in (1536, 1024, 768):
            if crop_sz > min(iw, ih):
                continue
            b_six, b_tgt, b_emp = [], [], []
            scale_768 = 768.0 / float(crop_sz)
            for y0 in range(0, ih - crop_sz + 1, 256):
                for x0 in range(0, iw - crop_sz + 1, 256):
                    win = [float(x0), float(y0), float(x0 + crop_sz), float(y0 + crop_sz)]
                    if any(boxes_overlap(eb, win) for eb in empty_boxes):
                        continue
                    if any(boxes_overlap(nb["bbox_xyxy"], win) for nb in non6_boxes):
                        continue
                    inside6 = [b for b in six_boxes if boxes_overlap(b["bbox_xyxy"], win) and box_strictly_inside(b["bbox_xyxy"], win, margin=4.0)]
                    if 1 <= len(inside6) <= 20:
                        sm768 = sum(1 for b in inside6 if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) * scale_768 < 48.0)
                        b_six.append((sm768, len({b["label"] for b in inside6}), bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], inside6))
                        by_cls = collections.defaultdict(list)
                        for b in inside6:
                            by_cls[b["label"]].append(b)
                        for cls_name, c_boxes in by_cls.items():
                            b_tgt.append((bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], cls_name, c_boxes))
                    halo = [win[0] - 16.0, win[1] - 16.0, win[2] + 16.0, win[3] + 16.0]
                    pres = {b["label"] for b in six_boxes if boxes_overlap(b["bbox_xyxy"], halo)}
                    abs_cls = [c for c in SIX_CLASSES if c not in pres]
                    if abs_cls and inside6:
                        b_emp.append((bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], abs_cls[(x0 + y0) % len(abs_cls)]))
            if len(b_six) >= 8:
                best_pack = (b_six, b_tgt, b_emp)
                break
            if len(b_six) > len(best_pack[0]):
                best_pack = (b_six, b_tgt, b_emp)
        six_cands.extend(best_pack[0])
        tgt_cands.extend(best_pack[1])
        emp_cands.extend(best_pack[2])

    six_cands.sort(key=lambda x: (-x[0], -x[1], x[2], x[3][1], x[3][0]))
    top_six = []
    by_b = collections.Counter()
    for item in six_cands:
        if by_b[item[2]] < 12:
            top_six.append(item)
            by_b[item[2]] += 1
    sel_six = pick_balanced(top_six, 96, 2, rng)
    sel_tgt = pick_balanced(tgt_cands, 48, 0, rng)
    sel_emp = pick_balanced(emp_cands, 48, 0, rng)
    assert len(sel_six) == 96 and len(sel_tgt) == 48 and len(sel_emp) == 48

    opened: Dict[str, Image.Image] = {}
    def get_img(bid: str) -> Image.Image:
        if bid not in opened:
            opened[bid] = Image.open(board_meta[bid]["png_path"]).convert("RGB")
        return opened[bid]

    fpic_six, fpic_tgt, fpic_emp = [], [], []
    for i, (_, _, bid, win, inside6) in enumerate(sel_six):
        tp = IMG_DIR / "qwen3_fpic16_768" / f"r21_fpic_six_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        objs = sorted(
            [{"bbox_2d": norm_box_1000(b["bbox_xyxy"], win), "label": b["label"]} for b in inside6],
            key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
        )
        tgt_txt = format_qwen3_native(objs)
        verify_sorted_native(tgt_txt, len(objs))
        fpic_six.append({
            "sample_id": f"r21_fpic_six_{i:03d}", "source": "fpic", "task": "six_class", "category": "six",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": FROZEN_DETECTION_PROMPT, "target_text": tgt_txt,
        })

    for i, (bid, win, cls_name, c_boxes) in enumerate(sel_tgt):
        tp = IMG_DIR / "qwen3_fpic16_768" / f"r21_fpic_tgt_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        objs = sorted(
            [{"bbox_2d": norm_box_1000(b["bbox_xyxy"], win), "label": cls_name} for b in c_boxes],
            key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
        )
        tgt_txt = format_qwen3_native(objs)
        verify_sorted_native(tgt_txt, len(objs))
        fpic_tgt.append({
            "sample_id": f"r21_fpic_tgt_{i:03d}", "source": "fpic", "task": cls_name, "category": "target",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": tgt_txt,
        })

    for i, (bid, win, abs_cls) in enumerate(sel_emp):
        tp = IMG_DIR / "qwen3_fpic16_768" / f"r21_fpic_emp_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        fpic_emp.append({
            "sample_id": f"r21_fpic_emp_{i:03d}", "source": "fpic", "task": abs_cls, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })
    for im in opened.values():
        im.close()

    r19_ms = [ms for st in json.loads(R19_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "six"]
    fics_tgt = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "target"]
    fics_emp = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "empty"]
    for ms in fics_six + fics_tgt + fics_emp:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] in TRAIN_FICS
    assert len(fics_six) == 96 and len(fics_tgt) == 48 and len(fics_emp) == 48

    for bucket in (fics_six, fics_tgt, fics_emp, fpic_six, fpic_tgt, fpic_emp):
        rng.shuffle(bucket)

    def build_steps(n_blocks: int) -> List[Dict[str, Any]]:
        out = []
        for k in range(n_blocks):
            out.append({"update_step": 4 * k + 1, "micro_steps": [fics_six[2 * k], fpic_tgt[k]]})
            out.append({"update_step": 4 * k + 2, "micro_steps": [fpic_six[2 * k], fics_emp[k]]})
            out.append({"update_step": 4 * k + 3, "micro_steps": [fics_six[2 * k + 1], fpic_emp[k]]})
            out.append({"update_step": 4 * k + 4, "micro_steps": [fpic_six[2 * k + 1], fics_tgt[k]]})
        return out

    armA_steps = build_steps(48)
    armB_steps = build_steps(32)
    assert len(armA_steps) == 192 and len(armB_steps) == 128

    armA_p = CACHE_DIR / "train_schedule_qwen3_r21_armA_fpic16_384.json"
    armB_p = CACHE_DIR / "train_schedule_qwen3_r21_armB_fpic16_256.json"
    write_json(armA_p, {"schema": "phase1_round21_armA_fpic16_384_v1", "steps": armA_steps})
    write_json(armB_p, {"schema": "phase1_round21_armB_fpic16_256_v1", "steps": armB_steps})

    armA_fpic_boards = collections.Counter(ms["physical_board"] for st in armA_steps for ms in st["micro_steps"] if ms["source"] == "fpic")
    armB_fpic_boards = collections.Counter(ms["physical_board"] for st in armB_steps for ms in st["micro_steps"] if ms["source"] == "fpic")

    proto = {
        "schema_version": "phase1_round21_frozen_protocol_v1",
        "seed": SEED,
        "pcb_2_purged": True,
        "train_fics_boards": sorted(TRAIN_FICS),
        "train_fpic_boards_16": TRAIN_FPIC_16,
        "forbidden_fpic_canon_excluded": sorted(FORBIDDEN_FPIC_CANON),
        "fpic_fetch_receipt": board_meta,
        "armA_fpic16_384_lr125e5": {
            "path": str(armA_p), "sha256": sha256_file(armA_p), "updates": 192, "samples": 384,
            "fpic_board_counts": dict(sorted(armA_fpic_boards.items())),
        },
        "armB_fpic16_256_lr15e5": {
            "path": str(armB_p), "sha256": sha256_file(armB_p), "updates": 128, "samples": 256,
            "fpic_board_counts": dict(sorted(armB_fpic_boards.items())),
        },
    }
    write_json(ART_DIR / "phase1_round21_frozen_protocol.json", proto)
    print(f"R21_PROTOCOL_OK boards={len(TRAIN_FPIC_16)} armA_updates=192 armB_updates=128 pcb2_purged=True")


if __name__ == "__main__":
    main()
