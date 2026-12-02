"""Phase 1 Round 22 CPU Data Preparation: Clean 11-Board High-Density (1024/1536->768 Only) 256-Sample Schedule."""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112922
SW_SRC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration32-20261126\software_copy\src")
R28_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts")
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
R6_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\scripts")
R12_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts")
R13_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts")
R17_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts")
R21_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round21-20261129\scripts")

R17_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\train_schedule_qwen3_r17_mix256_native_fmt.json")
R21_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_frozen_protocol.json")

for _p in (str(SW_SRC), str(R28_SCRIPTS), str(R6_SCRIPTS), str(R12_SCRIPTS), str(R13_SCRIPTS), str(R17_SCRIPTS), str(R21_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import FORBIDDEN_FICS, SIX_CLASSES, TEST_FICS, TRAIN_FICS, sha256_file, write_json  # noqa: E402
from build_phase1_round13_protocol import norm_box_1000, qwen3_single_prompt, save_resized_crop  # noqa: E402
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from build_phase1_round21_protocol import FORBIDDEN_FPIC_CANON, pick_balanced, verify_sorted_native  # noqa: E402
from pcb_vlm.evaluation.final_demo_service import FROZEN_DETECTION_PROMPT  # noqa: E402
from prepare_phase1_round06 import box_strictly_inside, boxes_overlap, parse_fpic_csv  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129")
IMG_DIR = CACHE_DIR / "images"

HI_11 = [
    "pcb_8f_cc_10", "pcb_18f_cc_12", "pcb_20f_cc_17", "pcb_49f_cc_26",
    "pcb_83f_cc_34", "pcb_87f_cc_33", "pcb_98f_cc_33", "pcb_19f_cc_12",
    "pcb_40f_cc_21", "pcb_43f_cc_14", "pcb_50f_cc_26",
]
for _bid in HI_11:
    _parts = _bid.split("_")
    assert f"{_parts[0]}_{_parts[1].rstrip('fb')}" not in FORBIDDEN_FPIC_CANON
assert "pcb_2f_cc_8" not in HI_11
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


def main() -> None:
    rng = random.Random(SEED)
    r21_meta = json.loads(R21_PROTO.read_text(encoding="utf-8"))["fpic_fetch_receipt"]

    six_cands, tgt_cands, emp_cands = [], [], []
    crop_by_board = {}
    for bid in HI_11:
        info = r21_meta[bid]
        png_p = pathlib.Path(info["png_path"])
        assert sha256_file(png_p) == info["png_sha256"]
        iw, ih = info["wh"]
        six_boxes, non6_boxes, empty_boxes = parse_fpic_csv(FPIC_SMD_DIR / f"{bid}_smd.csv")
        chosen_pack = None
        for crop_sz in (1536, 1024):
            b_six, b_tgt, b_emp = [], [], []
            scale_768 = 768.0 / float(crop_sz)
            for y0 in range(0, ih - crop_sz + 1, 256):
                for x0 in range(0, iw - crop_sz + 1, 256):
                    win = [float(x0), float(y0), float(x0 + crop_sz), float(y0 + crop_sz)]
                    if any(boxes_overlap(eb, win) for eb in empty_boxes) or any(boxes_overlap(nb["bbox_xyxy"], win) for nb in non6_boxes):
                        continue
                    inside6 = [b for b in six_boxes if boxes_overlap(b["bbox_xyxy"], win) and box_strictly_inside(b["bbox_xyxy"], win, margin=4.0)]
                    if 4 <= len(inside6) <= 20:
                        sm768 = sum(1 for b in inside6 if max(b["bbox_xyxy"][2] - b["bbox_xyxy"][0], b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) * scale_768 < 48.0)
                        b_six.append((sm768, len(inside6), len({b["label"] for b in inside6}), bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], inside6))
                        by_cls = collections.defaultdict(list)
                        for b in inside6:
                            by_cls[b["label"]].append(b)
                        for cls_name, c_boxes in by_cls.items():
                            if 1 <= len(c_boxes) <= 12:
                                b_tgt.append((bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], cls_name, c_boxes))
                    halo = [win[0] - 16.0, win[1] - 16.0, win[2] + 16.0, win[3] + 16.0]
                    pres = {b["label"] for b in six_boxes if boxes_overlap(b["bbox_xyxy"], halo)}
                    abs_cls = [c for c in SIX_CLASSES if c not in pres]
                    if abs_cls and inside6:
                        b_emp.append((bid, [x0, y0, x0 + crop_sz, y0 + crop_sz], abs_cls[(x0 + y0) % len(abs_cls)]))
            if len(b_six) >= 6 or crop_sz == 1024:
                chosen_pack = (crop_sz, b_six, b_tgt, b_emp)
                break
        crop_by_board[bid] = chosen_pack[0]
        six_cands.extend(chosen_pack[1])
        tgt_cands.extend(chosen_pack[2])
        emp_cands.extend(chosen_pack[3])

    six_cands.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], x[4][1], x[4][0]))
    top_six = []
    by_b = collections.Counter()
    for item in six_cands:
        if by_b[item[3]] < 12:
            top_six.append(item)
            by_b[item[3]] += 1
    sel_six = top_six[:64]
    assert len({x[3] for x in sel_six}) >= 6, "Expected >= 6 distinct FPIC boards in sel_six"
    sel_tgt = pick_balanced(tgt_cands, 32, 0, rng)
    sel_emp = pick_balanced(emp_cands, 32, 0, rng)
    assert len(sel_six) == 64 and len(sel_tgt) == 32 and len(sel_emp) == 32

    opened: Dict[str, Image.Image] = {}
    def get_img(bid: str) -> Image.Image:
        if bid not in opened:
            opened[bid] = Image.open(r21_meta[bid]["png_path"]).convert("RGB")
        return opened[bid]

    fpic_six, fpic_tgt, fpic_emp = [], [], []
    tot_b = tot_sm = 0
    for i, (_, _, _, bid, win, inside6) in enumerate(sel_six):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r22_fpic_six_{i:03d}_{bid}.png"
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
            "sample_id": f"r22_fpic_six_{i:03d}", "source": "fpic", "task": "six_class", "category": "six",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": FROZEN_DETECTION_PROMPT, "target_text": tgt_txt,
        })

    avg_b = tot_b / 64.0
    sm_pct = 100.0 * tot_sm / float(tot_b)
    assert avg_b >= 9.5 and sm_pct >= 60.0, f"Density check failed: avg_b={avg_b:.2f}, sm_pct={sm_pct:.1f}%"

    for i, (bid, win, cls_name, c_boxes) in enumerate(sel_tgt):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r22_fpic_tgt_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        objs = sorted(
            [{"bbox_2d": norm_box_1000(b["bbox_xyxy"], win), "label": cls_name} for b in c_boxes],
            key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
        )
        tgt_txt = format_qwen3_native(objs)
        verify_sorted_native(tgt_txt, len(objs))
        fpic_tgt.append({
            "sample_id": f"r22_fpic_tgt_{i:03d}", "source": "fpic", "task": cls_name, "category": "target",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": tgt_txt,
        })

    for i, (bid, win, abs_cls) in enumerate(sel_emp):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r22_fpic_emp_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        fpic_emp.append({
            "sample_id": f"r22_fpic_emp_{i:03d}", "source": "fpic", "task": abs_cls, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })
    for im in opened.values():
        im.close()

    r17_ms = [ms for st in json.loads(R17_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six, fics_tgt, fics_emp = [], [], []
    for ms in r17_ms:
        if ms["source"] != "fics":
            continue
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] in TRAIN_FICS
        if ms["category"] == "empty":
            fics_emp.append(ms)
        else:
            lines = [ln for ln in ms["target_text"].strip().splitlines()][1:-1]
            objs = sorted(json.loads("\n".join(lines)), key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]))
            nt = format_qwen3_native(objs)
            verify_sorted_native(nt, len(objs))
            if ms["category"] == "six":
                fics_six.append({**ms, "target_text": nt})
            else:
                fics_tgt.append({**ms, "target_text": nt})
    assert len(fics_six) == 64 and len(fics_tgt) == 32 and len(fics_emp) == 32

    for bucket in (fics_six, fics_tgt, fics_emp, fpic_six, fpic_tgt, fpic_emp):
        rng.shuffle(bucket)

    steps = []
    for k in range(32):
        steps.append({"update_step": 4 * k + 1, "micro_steps": [fics_six[2 * k], fpic_tgt[k]]})
        steps.append({"update_step": 4 * k + 2, "micro_steps": [fpic_six[2 * k], fics_emp[k]]})
        steps.append({"update_step": 4 * k + 3, "micro_steps": [fics_six[2 * k + 1], fpic_emp[k]]})
        steps.append({"update_step": 4 * k + 4, "micro_steps": [fpic_six[2 * k + 1], fics_tgt[k]]})

    sched_p = CACHE_DIR / "train_schedule_qwen3_r22_clean256_dense.json"
    write_json(sched_p, {"schema": "phase1_round22_clean256_dense_v1", "steps": steps})
    fpic_counts = collections.Counter(ms["physical_board"] for ms in (fpic_six + fpic_tgt + fpic_emp))
    proto = {
        "schema_version": "phase1_round22_frozen_protocol_v1",
        "seed": SEED,
        "pcb_2_purged": True,
        "fpic_boards_11": HI_11,
        "crop_by_board": crop_by_board,
        "fpic_board_counts": dict(sorted(fpic_counts.items())),
        "fpic_six_avg_boxes": round(avg_b, 2),
        "fpic_six_small_lt48_pct": round(sm_pct, 1),
        "schedule": {"path": str(sched_p), "sha256": sha256_file(sched_p), "updates": 128, "samples": 256},
    }
    write_json(ART_DIR / "phase1_round22_frozen_protocol.json", proto)
    print(f"R22_PROTOCOL_OK updates=128 fpic_boards={len(fpic_counts)} fpic_avg_b={avg_b:.2f} fpic_sm_pct={sm_pct:.1f}%")


if __name__ == "__main__":
    main()
