"""Phase 1 Round 25 CPU Data Preparation: Class-Balanced Empty Refusal on Exact R22 Positive Samples."""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112925
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
R6_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\scripts")
R12_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts")
R13_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts")
R21_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round21-20261129\scripts")
R22_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\scripts")

R19_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\train_schedule_qwen3_r19_mix384_sorted.json")
R21_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_frozen_protocol.json")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")

for _p in (str(R6_SCRIPTS), str(R12_SCRIPTS), str(R13_SCRIPTS), str(R21_SCRIPTS), str(R22_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import FORBIDDEN_FICS, SIX_CLASSES, TEST_FICS, TRAIN_FICS, sha256_file, write_json  # noqa: E402
from build_phase1_round13_protocol import qwen3_single_prompt, save_resized_crop  # noqa: E402
from build_phase1_round21_protocol import FORBIDDEN_FPIC_CANON, pick_balanced  # noqa: E402
from build_phase1_round22_protocol import HI_11  # noqa: E402
from prepare_phase1_round06 import box_strictly_inside, boxes_overlap, parse_fpic_csv  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round25-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round25-20261129")
IMG_DIR = CACHE_DIR / "images"

assert "pcb_2f_cc_8" not in HI_11
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


def main() -> None:
    rng = random.Random(SEED)
    r22_ms = [ms for st in json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six = [ms for ms in r22_ms if ms["source"] == "fics" and ms["category"] == "six"]
    fpic_six = [ms for ms in r22_ms if ms["source"] == "fpic" and ms["category"] == "six"]
    fics_tgt = [ms for ms in r22_ms if ms["source"] == "fics" and ms["category"] == "target"]
    fpic_tgt = [ms for ms in r22_ms if ms["source"] == "fpic" and ms["category"] == "target"]
    for ms in fics_six + fpic_six + fics_tgt + fpic_tgt:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] != "pcb_2f_cc_8"
    assert len(fics_six) == 64 and len(fpic_six) == 64 and len(fics_tgt) == 32 and len(fpic_tgt) == 32

    # Build 32 class-balanced FICS empty samples from R19's 48 FICS empty pool
    r19_ms = [ms for st in json.loads(R19_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    r19_fics_emp = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "empty"]
    for ms in r19_fics_emp:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] in TRAIN_FICS
    fics_emp_raw = pick_balanced([(ms["task"], ms) for ms in r19_fics_emp], 32, 0, rng)
    fics_emp = [x[1] for x in fics_emp_raw]
    assert len(fics_emp) == 32

    # Build 32 class-balanced FPIC empty samples across all 11 clean boards & all halo-absent classes
    r21_meta = json.loads(R21_PROTO.read_text(encoding="utf-8"))["fpic_fetch_receipt"]
    fpic_emp_cands = []
    for bid in HI_11:
        _parts = bid.split("_")
        assert f"{_parts[0]}_{_parts[1].rstrip('fb')}" not in FORBIDDEN_FPIC_CANON
        info = r21_meta[bid]
        iw, ih = info["wh"]
        six_boxes, non6_boxes, empty_boxes = parse_fpic_csv(FPIC_SMD_DIR / f"{bid}_smd.csv")
        for crop_sz in (1536, 1024):
            b_emp = []
            for y0 in range(0, ih - crop_sz + 1, 256):
                for x0 in range(0, iw - crop_sz + 1, 256):
                    win = [float(x0), float(y0), float(x0 + crop_sz), float(y0 + crop_sz)]
                    if any(boxes_overlap(eb, win) for eb in empty_boxes) or any(boxes_overlap(nb["bbox_xyxy"], win) for nb in non6_boxes):
                        continue
                    inside6 = [b for b in six_boxes if boxes_overlap(b["bbox_xyxy"], win) and box_strictly_inside(b["bbox_xyxy"], win, margin=4.0)]
                    if not inside6:
                        continue
                    halo = [win[0] - 16.0, win[1] - 16.0, win[2] + 16.0, win[3] + 16.0]
                    pres = {b["label"] for b in six_boxes if boxes_overlap(b["bbox_xyxy"], halo)}
                    for abs_cls in SIX_CLASSES:
                        if abs_cls not in pres:
                            b_emp.append((abs_cls, bid, [x0, y0, x0 + crop_sz, y0 + crop_sz]))
            if len(b_emp) >= 10 or crop_sz == 1024:
                fpic_emp_cands.extend(b_emp)
                break

    # Prioritize classes underrepresented in fics_emp (and transistor >= 6 in fpic_emp)
    fics_emp_counts = collections.Counter(ms["task"] for ms in fics_emp)
    by_cls = collections.defaultdict(list)
    for item in fpic_emp_cands:
        by_cls[item[0]].append(item)
    for c in by_cls:
        rng.shuffle(by_cls[c])

    sel_fpic_emp = []
    # First guarantee transistor gets 8 FPIC slots, then balance total counts across all 6 classes
    for _ in range(8):
        if by_cls["transistor"]:
            sel_fpic_emp.append(by_cls["transistor"].pop(0))
    tot_counts = collections.Counter(fics_emp_counts)
    for x in sel_fpic_emp:
        tot_counts[x[0]] += 1
    while len(sel_fpic_emp) < 32:
        avail = [c for c in SIX_CLASSES if by_cls[c]]
        assert avail, "Ran out of FPIC empty candidates"
        avail.sort(key=lambda c: (tot_counts[c], c))
        pick_c = avail[0]
        sel_fpic_emp.append(by_cls[pick_c].pop(0))
        tot_counts[pick_c] += 1

    opened: Dict[str, Image.Image] = {}
    def get_img(bid: str) -> Image.Image:
        if bid not in opened:
            opened[bid] = Image.open(r21_meta[bid]["png_path"]).convert("RGB")
        return opened[bid]

    fpic_emp = []
    for i, (abs_cls, bid, win) in enumerate(sel_fpic_emp):
        tp = IMG_DIR / "qwen3_fpic11_emp_768" / f"r25_fpic_emp_{i:03d}_{bid}_{abs_cls}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        fpic_emp.append({
            "sample_id": f"r25_fpic_emp_{i:03d}", "source": "fpic", "task": abs_cls, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })
    for im in opened.values():
        im.close()

    all_emp_counts = collections.Counter(ms["task"] for ms in (fics_emp + fpic_emp))
    assert all_emp_counts["transistor"] >= 12, f"Expected transistor >= 12, got {all_emp_counts}"

    for bkt in (fics_six, fpic_six, fics_tgt, fpic_tgt, fics_emp, fpic_emp):
        rng.shuffle(bkt)

    # Ensure at least one fics_emp transistor and one fpic_emp transistor sit in the last 16 steps (k in 28..31)
    for arr in (fics_emp, fpic_emp):
        if not any(m["task"] == "transistor" for m in arr[28:32]):
            idx = next(i for i, m in enumerate(arr[:28]) if m["task"] == "transistor")
            arr[idx], arr[30] = arr[30], arr[idx]

    steps = []
    for k in range(32):
        steps.append({"update_step": 4 * k + 1, "micro_steps": [fics_six[2 * k], fpic_tgt[k]]})
        steps.append({"update_step": 4 * k + 2, "micro_steps": [fpic_six[2 * k], fics_emp[k]]})
        steps.append({"update_step": 4 * k + 3, "micro_steps": [fics_six[2 * k + 1], fpic_emp[k]]})
        steps.append({"update_step": 4 * k + 4, "micro_steps": [fpic_six[2 * k + 1], fics_tgt[k]]})

    sched_p = CACHE_DIR / "train_schedule_qwen3_r25_rebal256.json"
    write_json(sched_p, {"schema": "phase1_round25_rebal256_v1", "steps": steps})
    proto = {
        "schema_version": "phase1_round25_frozen_protocol_v1",
        "seed": SEED,
        "pcb_2_purged": True,
        "empty_class_counts": dict(sorted(all_emp_counts.items())),
        "schedule": {"path": str(sched_p), "sha256": sha256_file(sched_p), "updates": 128, "samples": 256},
    }
    write_json(ART_DIR / "phase1_round25_frozen_protocol.json", proto)
    print(f"R25_PROTOCOL_OK updates=128 empty_counts={dict(sorted(all_emp_counts.items()))}")


if __name__ == "__main__":
    main()
