"""Phase 1 Round 55 Protocol & 48-Tile Mining Manifest Builder (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R45_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round45-20261129\phase1_round45_frozen_protocol.json")
R54_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round54-20261129\phase1_round54_frozen_protocol.json")
R54_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round54-20261129\raw")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")

if R12_SCRIPTS not in sys.path:
    sys.path.insert(0, R12_SCRIPTS)
from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round55-20261129")

TARGET_MODULES_VIS_LLM = (
    r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.(merger|deepstack_merger_list\.\d+)\.(linear_fc1|linear_fc2)"
    r"|visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))$"
)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    sched_sha = sha256_file(R22_SCHED)
    assert sched_sha == EXPECTED_R22_SHA
    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]

    six_by_board: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_tiles = set()
    train_boards = set()
    for st in steps:
        for ms in st["micro_steps"]:
            train_boards.add(ms["physical_board"])
            p = ms["tile_png_path"]
            if ms["category"] == "six" and p not in seen_tiles:
                seen_tiles.add(p)
                boxes = []
                for m in re.finditer(r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([a-z]+)"', ms["target_text"]):
                    x1, y1, x2, y2 = [int(v) * 768.0 / 1000.0 for v in m.groups()[:4]]
                    boxes.append({"label": m.group(5), "bbox_xyxy": [x1, y1, x2, y2]})
                six_by_board[ms["physical_board"]].append({
                    "tile_png_path": p,
                    "tile_sha256": ms["tile_sha256"],
                    "physical_board": ms["physical_board"],
                    "prompt_text": ms["prompt_text"],
                    "boxes": boxes,
                })

    eval_boards = set()
    for p, key in (
        (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
        (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
    ):
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            eval_boards.add(c["family"])
    assert len(train_boards & eval_boards) == 0, f"Board leakage: {train_boards & eval_boards}"

    # Round-robin 48 diverse tiles across physical boards
    rng = random.Random(55)
    boards_sorted = sorted(six_by_board.keys())
    for b in boards_sorted:
        rng.shuffle(six_by_board[b])
    mine_tiles: List[Dict[str, Any]] = []
    idx_by_b = {b: 0 for b in boards_sorted}
    while len(mine_tiles) < 48:
        progressed = False
        for b in boards_sorted:
            if idx_by_b[b] < len(six_by_board[b]):
                mine_tiles.append(six_by_board[b][idx_by_b[b]])
                idx_by_b[b] += 1
                progressed = True
                if len(mine_tiles) >= 48:
                    break
        if not progressed:
            break
    assert len(mine_tiles) == 48

    mine_manifest_p = CACHE_DIR / "r55_mine_tiles_48.json"
    write_json(mine_manifest_p, {"total": len(mine_tiles), "tiles": mine_tiles})

    r45_proto = json.loads(R45_PROTO.read_text(encoding="utf-8"))
    r22_info = r45_proto["ckpts"]["r22"]
    assert sha256_file(pathlib.Path(r22_info["weights_file"])) == r22_info["weights_sha256"]

    r54_rec = json.loads((R54_RAW / "stage1_qwen3_r54_armA_r54_ref2_vis_s54_train_receipt.json").read_text(encoding="utf-8"))
    r54_armA_ckpt = r54_rec["saved_checkpoints"]["step_400"]
    assert sha256_file(pathlib.Path(r54_armA_ckpt["weights_file"])) == r54_armA_ckpt["weights_sha256"]

    r54_proto = json.loads(R54_PROTO.read_text(encoding="utf-8"))
    cached_files = dict(r54_proto["cached_files"])
    for k, p in (
        ("r54_armA_p1", R54_RAW / "stage1_qwen3_r54_armA_r54_ref2_vis_s54_p1_refined.json"),
        ("r54_armB_p1", R54_RAW / "stage1_qwen3_r54_armB_r54_ref2_vis_s55_p1_refined.json"),
        ("r54_armA_p2", R54_RAW / "stage1_qwen3_r54_armA_r54_ref2_vis_s54_p2_refined.json"),
        ("r54_armB_p2", R54_RAW / "stage1_qwen3_r54_armB_r54_ref2_vis_s55_p2_refined.json"),
        ("r54_ver4_tta4", R54_RAW / "stage1_qwen3_r54_ver4_tta4.json"),
    ):
        assert p.exists(), f"Missing R54 file: {p}"
        cached_files[k] = {"path": str(p), "sha256": sha256_file(p)}

    proto = {
        "schema_version": "phase1_round55_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "board_overlap": 0,
        "schedule": {"path": str(R22_SCHED), "sha256": sched_sha},
        "mine_tiles_manifest": str(mine_manifest_p),
        "mine_tiles_count": len(mine_tiles),
        "r22_ckpt": {
            "dir": r22_info["dir"], "weights_file": r22_info["weights_file"], "weights_sha256": r22_info["weights_sha256"],
        },
        "r54_armA_ckpt": {
            "dir": r54_armA_ckpt["dir"], "weights_file": r54_armA_ckpt["weights_file"], "weights_sha256": r54_armA_ckpt["weights_sha256"],
        },
        "crop_params": {"out_size": 256, "context_scale": 2.5, "min_crop_side": 96.0},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "wbf_iou": 0.55, "ref_agree_iou": 0.30, "p2_shift_iou": 0.78},
        "arms": {
            "armA_r55_ver3_vis_s56": {
                "seed": 56, "manifest": str(CACHE_DIR / "crops_train_s56.json"),
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
            "armB_r55_ver3_vis_s57": {
                "seed": 57, "manifest": str(CACHE_DIR / "crops_train_s57.json"),
                "target_modules": TARGET_MODULES_VIS_LLM, "expected_vis_modules": 104,
                "grad_accum": 4, "peak_lr": 2.5e-5, "min_lr": 2.5e-6, "warmup": 30,
            },
        },
        "cached_files": cached_files,
        "template_files": r54_proto["template_files"],
    }
    write_json(ART_DIR / "phase1_round55_frozen_protocol.json", proto)
    print(f"R55_PROTOCOL_OK board_overlap=0 mine_tiles={len(mine_tiles)}", flush=True)


if __name__ == "__main__":
    main()
