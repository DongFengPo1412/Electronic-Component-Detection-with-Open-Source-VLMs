"""Phase 1 Round 26 CPU Data Preparation: Clean 11-Board Dense 256-Sample emp80 Schedule."""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112926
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

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round26-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round26-20261129")
IMG_DIR = CACHE_DIR / "images"

assert "pcb_2f_cc_8" not in HI_11
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


def main() -> None:
    rng = random.Random(SEED)
    r22_ms = [ms for st in json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six = [ms for ms in r22_ms if ms["source"] == "fics" and ms["category"] == "six"]
    fpic_six = [ms for ms in r22_ms if ms["source"] == "fpic" and ms["category"] == "six"]
    fics_tgt_32 = [ms for ms in r22_ms if ms["source"] == "fics" and ms["category"] == "target"]
    fpic_tgt_32 = [ms for ms in r22_ms if ms["source"] == "fpic" and ms["category"] == "target"]
    for ms in fics_six + fpic_six + fics_tgt_32 + fpic_tgt_32:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] != "pcb_2f_cc_8"
    assert len(fics_six) == 64 and len(fpic_six) == 64 and len(fics_tgt_32) == 32 and len(fpic_tgt_32) == 32

    fics_tgt = [x[1] for x in pick_balanced([(m["task"], m) for m in fics_tgt_32], 24, 0, rng)]
    fpic_tgt = [x[1] for x in pick_balanced([(m["task"], m) for m in fpic_tgt_32], 24, 0, rng)]
    assert len(fics_tgt) == 24 and len(fpic_tgt) == 24

    r19_ms = [ms for st in json.loads(R19_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    r19_fics_emp = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "empty"]
    for ms in r19_fics_emp:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] in TRAIN_FICS
    fics_emp = [x[1] for x in pick_balanced([(m["task"], m) for m in r19_fics_emp], 40, 0, rng)]
    assert len(fics_emp) == 40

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

    fics_emp_counts = collections.Counter(ms["task"] for ms in fics_emp)
    by_cls = collections.defaultdict(list)
    for item in fpic_emp_cands:
        by_cls[item[0]].append(item)
    for c in by_cls:
        rng.shuffle(by_cls[c])

    sel_fpic_emp = []
    for _ in range(10):
        if by_cls["transistor"]:
            sel_fpic_emp.append(by_cls["transistor"].pop(0))
    tot_counts = collections.Counter(fics_emp_counts)
    for x in sel_fpic_emp:
        tot_counts[x[0]] += 1
    while len(sel_fpic_emp) < 40:
        avail = [c for c in SIX_CLASSES if by_cls[c]]
        assert avail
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
        tp = IMG_DIR / "qwen3_fpic11_emp_768" / f"r26_fpic_emp_{i:03d}_{bid}_{abs_cls}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        fpic_emp.append({
            "sample_id": f"r26_fpic_emp_{i:03d}", "source": "fpic", "task": abs_cls, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })
    for im in opened.values():
        im.close()

    all_emp_counts = collections.Counter(ms["task"] for ms in (fics_emp + fpic_emp))
    assert all_emp_counts["transistor"] >= 16, f"Expected transistor >= 16, got {all_emp_counts}"

    for bkt in (fics_six, fpic_six, fics_tgt, fpic_tgt, fics_emp, fpic_emp):
        rng.shuffle(bkt)

    for arr in (fics_emp, fpic_emp):
        if not any(m["task"] == "transistor" for m in arr[35:40]):
            idx = next(i for i, m in enumerate(arr[:35]) if m["task"] == "transistor")
            arr[idx], arr[38] = arr[38], arr[idx]

    # 8 blocks x 16 updates = 128 updates
    steps = []
    u = 1
    for blk in range(8):
        fp_s = [
            fpic_emp[5 * blk + 0], fpic_tgt[3 * blk + 0], fpic_emp[5 * blk + 1], fpic_emp[5 * blk + 2],
            fpic_tgt[3 * blk + 1], fpic_emp[5 * blk + 3], fpic_tgt[3 * blk + 2], fpic_emp[5 * blk + 4],
        ]
        fi_s = [
            fics_tgt[3 * blk + 0], fics_emp[5 * blk + 0], fics_emp[5 * blk + 1], fics_tgt[3 * blk + 1],
            fics_emp[5 * blk + 2], fics_tgt[3 * blk + 2], fics_emp[5 * blk + 3], fics_emp[5 * blk + 4],
        ]
        for j in range(8):
            steps.append({"update_step": u, "micro_steps": [fics_six[8 * blk + j], fp_s[j]]}); u += 1
            steps.append({"update_step": u, "micro_steps": [fpic_six[8 * blk + j], fi_s[j]]}); u += 1
    assert len(steps) == 128

    sched_p = CACHE_DIR / "train_schedule_qwen3_r26_clean256_emp80.json"
    write_json(sched_p, {"schema": "phase1_round26_clean256_emp80_v1", "steps": steps})
    proto = {
        "schema_version": "phase1_round26_frozen_protocol_v1",
        "seed": SEED,
        "pcb_2_purged": True,
        "empty_class_counts": dict(sorted(all_emp_counts.items())),
        "schedule": {"path": str(sched_p), "sha256": sha256_file(sched_p), "updates": 128, "samples": 256},
    }
    write_json(ART_DIR / "phase1_round26_frozen_protocol.json", proto)
    print(f"R26_PROTOCOL_OK updates=128 empty_counts={dict(sorted(all_emp_counts.items()))}")


if __name__ == "__main__":
    main()
