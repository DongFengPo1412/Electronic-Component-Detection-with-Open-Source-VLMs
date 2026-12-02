"""Phase 1 Round 23 CPU Data Preparation: Clean 11-Board Dense 320-Sample Schedule (60% Empty Refusal)."""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SEED = 2026112923
SW_SRC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration32-20261126\software_copy\src")
R28_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration28-20261126\scripts")
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
R6_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\scripts")
R12_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts")
R13_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts")
R17_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\scripts")
R21_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round21-20261129\scripts")
R22_SCRIPTS = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\scripts")

R17_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round17-20261129\train_schedule_qwen3_r17_mix256_native_fmt.json")
R19_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\train_schedule_qwen3_r19_mix384_sorted.json")
R21_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_frozen_protocol.json")

for _p in (str(SW_SRC), str(R28_SCRIPTS), str(R6_SCRIPTS), str(R12_SCRIPTS), str(R13_SCRIPTS), str(R17_SCRIPTS), str(R21_SCRIPTS), str(R22_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import FORBIDDEN_FICS, SIX_CLASSES, TEST_FICS, TRAIN_FICS, sha256_file, write_json  # noqa: E402
from build_phase1_round13_protocol import norm_box_1000, qwen3_single_prompt, save_resized_crop  # noqa: E402
from build_phase1_round17_protocol import format_qwen3_native  # noqa: E402
from build_phase1_round21_protocol import FORBIDDEN_FPIC_CANON, pick_balanced, verify_sorted_native  # noqa: E402
from build_phase1_round22_protocol import HI_11  # noqa: E402
from pcb_vlm.evaluation.final_demo_service import FROZEN_DETECTION_PROMPT  # noqa: E402
from prepare_phase1_round06 import box_strictly_inside, boxes_overlap, parse_fpic_csv  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round23-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round23-20261129")
IMG_DIR = CACHE_DIR / "images"

assert "pcb_2f_cc_8" not in HI_11
assert TRAIN_FICS.isdisjoint(TEST_FICS) and TRAIN_FICS.isdisjoint(FORBIDDEN_FICS)


def sort_native_ms(ms: Dict[str, Any]) -> Dict[str, Any]:
    lines = [ln for ln in ms["target_text"].strip().splitlines()][1:-1]
    objs = sorted(json.loads("\n".join(lines)), key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]))
    nt = format_qwen3_native(objs)
    verify_sorted_native(nt, len(objs))
    return {**ms, "target_text": nt}


def count_sm768_in_ms(ms: Dict[str, Any]) -> int:
    lines = [ln for ln in ms["target_text"].strip().splitlines()][1:-1]
    objs = json.loads("\n".join(lines))
    return sum(1 for o in objs if max(o["bbox_2d"][2] - o["bbox_2d"][0], o["bbox_2d"][3] - o["bbox_2d"][1]) * 0.768 < 48.0)


def main() -> None:
    rng = random.Random(SEED)
    r21_meta = json.loads(R21_PROTO.read_text(encoding="utf-8"))["fpic_fetch_receipt"]

    six_cands, tgt_cands, emp_cands = [], [], []
    for bid in HI_11:
        _parts = bid.split("_")
        assert f"{_parts[0]}_{_parts[1].rstrip('fb')}" not in FORBIDDEN_FPIC_CANON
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
                chosen_pack = (b_six, b_tgt, b_emp)
                break
        six_cands.extend(chosen_pack[0])
        tgt_cands.extend(chosen_pack[1])
        emp_cands.extend(chosen_pack[2])

    six_cands.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], x[4][1], x[4][0]))
    top_six = []
    by_b = collections.Counter()
    for item in six_cands:
        if by_b[item[3]] < 16:
            top_six.append(item)
            by_b[item[3]] += 1
    sel_six = top_six[:80]
    assert len(sel_six) == 80 and len({x[3] for x in sel_six}) >= 7
    sel_tgt = pick_balanced(tgt_cands, 32, 0, rng)
    sel_emp = pick_balanced(emp_cands, 48, 0, rng)
    assert len(sel_tgt) == 32 and len(sel_emp) == 48

    opened: Dict[str, Image.Image] = {}
    def get_img(bid: str) -> Image.Image:
        if bid not in opened:
            opened[bid] = Image.open(r21_meta[bid]["png_path"]).convert("RGB")
        return opened[bid]

    fpic_six, fpic_tgt, fpic_emp = [], [], []
    tot_b = tot_sm = 0
    for i, (_, _, _, bid, win, inside6) in enumerate(sel_six):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r23_fpic_six_{i:03d}_{bid}.png"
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
            "sample_id": f"r23_fpic_six_{i:03d}", "source": "fpic", "task": "six_class", "category": "six",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": FROZEN_DETECTION_PROMPT, "target_text": tgt_txt,
        })

    avg_b = tot_b / 80.0
    sm_pct = 100.0 * tot_sm / float(tot_b)
    assert avg_b >= 10.5 and sm_pct >= 65.0, f"Density check failed: avg_b={avg_b:.2f}, sm_pct={sm_pct:.1f}%"

    for i, (bid, win, cls_name, c_boxes) in enumerate(sel_tgt):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r23_fpic_tgt_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        objs = sorted(
            [{"bbox_2d": norm_box_1000(b["bbox_xyxy"], win), "label": cls_name} for b in c_boxes],
            key=lambda o: (o["bbox_2d"][1], o["bbox_2d"][0], o["bbox_2d"][3], o["bbox_2d"][2], o["label"]),
        )
        tgt_txt = format_qwen3_native(objs)
        verify_sorted_native(tgt_txt, len(objs))
        fpic_tgt.append({
            "sample_id": f"r23_fpic_tgt_{i:03d}", "source": "fpic", "task": cls_name, "category": "target",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(cls_name), "target_text": tgt_txt,
        })

    for i, (bid, win, abs_cls) in enumerate(sel_emp):
        tp = IMG_DIR / "qwen3_fpic11_768" / f"r23_fpic_emp_{i:03d}_{bid}.png"
        tsha = save_resized_crop(get_img(bid), win, 768, tp)
        fpic_emp.append({
            "sample_id": f"r23_fpic_emp_{i:03d}", "source": "fpic", "task": abs_cls, "category": "empty",
            "physical_board": bid, "tile_png_path": str(tp), "tile_sha256": tsha,
            "prompt_text": qwen3_single_prompt(abs_cls), "target_text": "[]",
        })
    for im in opened.values():
        im.close()

    r17_ms = [ms for st in json.loads(R17_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six_64 = [sort_native_ms(ms) for ms in r17_ms if ms["source"] == "fics" and ms["category"] == "six"]
    fics_tgt_32 = [sort_native_ms(ms) for ms in r17_ms if ms["source"] == "fics" and ms["category"] == "target"]
    r17_six_shas = {ms["tile_sha256"] for ms in fics_six_64}

    r19_ms = [ms for st in json.loads(R19_SCHED.read_text(encoding="utf-8"))["steps"] for ms in st["micro_steps"]]
    fics_six_extra = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "six" and ms["tile_sha256"] not in r17_six_shas]
    fics_six_extra.sort(key=lambda m: (-count_sm768_in_ms(m), m["sample_id"]))
    fics_six = fics_six_64 + fics_six_extra[:16]
    fics_emp = [ms for ms in r19_ms if ms["source"] == "fics" and ms["category"] == "empty"]
    for ms in fics_six + fics_tgt_32 + fics_emp:
        assert sha256_file(pathlib.Path(ms["tile_png_path"])) == ms["tile_sha256"]
        assert ms["physical_board"] in TRAIN_FICS
    assert len(fics_six) == 80 and len(fics_tgt_32) == 32 and len(fics_emp) == 48

    for bkt in (fics_six, fics_tgt_32, fics_emp, fpic_six, fpic_tgt, fpic_emp):
        rng.shuffle(bkt)

    steps = []
    u = 1
    for blk in range(16):
        # 5-step half-cycle: 2 target + 3 empty; 10 updates per block
        fpic_singles = [fpic_tgt[2 * blk], fpic_emp[3 * blk], fpic_emp[3 * blk + 1], fpic_tgt[2 * blk + 1], fpic_emp[3 * blk + 2]]
        fics_singles = [fics_emp[3 * blk], fics_tgt_32[2 * blk], fics_emp[3 * blk + 1], fics_tgt_32[2 * blk + 1], fics_emp[3 * blk + 2]]
        for j in range(5):
            steps.append({"update_step": u, "micro_steps": [fics_six[5 * blk + j], fpic_singles[j]]}); u += 1
            steps.append({"update_step": u, "micro_steps": [fpic_six[5 * blk + j], fics_singles[j]]}); u += 1
    assert len(steps) == 160

    sched_p = CACHE_DIR / "train_schedule_qwen3_r23_clean320_dense.json"
    write_json(sched_p, {"schema": "phase1_round23_clean320_dense_v1", "steps": steps})
    proto = {
        "schema_version": "phase1_round23_frozen_protocol_v1",
        "seed": SEED,
        "pcb_2_purged": True,
        "fpic_six_avg_boxes": round(avg_b, 2),
        "fpic_six_small_lt48_pct": round(sm_pct, 1),
        "fpic_six_boards": len({x[3] for x in sel_six}),
        "schedule": {"path": str(sched_p), "sha256": sha256_file(sched_p), "updates": 160, "samples": 320},
    }
    write_json(ART_DIR / "phase1_round23_frozen_protocol.json", proto)
    print(f"R23_PROTOCOL_OK updates=160 samples=320 fpic_avg_b={avg_b:.2f} fpic_sm_pct={sm_pct:.1f}%")


if __name__ == "__main__":
    main()
