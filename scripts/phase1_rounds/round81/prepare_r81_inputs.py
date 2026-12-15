"""Prepare Round 81 inputs and frozen protocol (no GT read):
1. Re-render all 550 frozen Qwen2 6-board Stage-2 proposals at 448x448 (context_scale=1.8, min_side=96.0)
   to match Crop7-v4 training geometry and remove context=2.5 vs 1.8 mismatch.
2. Normalize and freeze 101 Stage-1 tiles across s4_front (66) + s20_front (35) for Resolution-Speed Pareto.
3. Freeze artifacts/protocol.json.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
for p in (R68_SCRIPTS, R76_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from prepare_r76_corpora import render_redbox_crop_aug  # noqa: E402

R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R75_ADAPTERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters")
R76_CORPUS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\corpus")
R76_ADAPTERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters")
R77_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs")
R80_CORPUS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\corpus")
R80_ADAPTERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters")

R81_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213")
R81_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round81-20261213")

SIDE_TIF_MAP: Dict[str, Path] = {
    "s1_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration08-20261122\extracted_new\s1\DSLR\img\s1_front.tif"),
    "s2_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration08-20261122\extracted_new\s2\DSLR\img\s2_front.tif"),
    "s3_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s3\DSLR\img\s3_front.tif"),
    "s4_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s4\DSLR\img\s4_front.tif"),
    "s20_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif"),
    "s30_front": Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration08-20261122\extracted_new\s30\DSLR\img\s30_front.tif"),
}

TILE_SPEC_KEYS = (
    "tile_index",
    "row",
    "col",
    "roi_x1",
    "roi_y1",
    "roi_x2",
    "roi_y2",
    "valid_w",
    "valid_h",
    "tile_size",
    "own_gx1",
    "own_gy1",
    "own_gx2",
    "own_gy2",
    "is_last_col",
    "is_last_row",
)


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("scripts", "inputs", "stage2_crops/q2_ctx18", "stage2_crops/pareto_512", "stage2_crops/pareto_384", "adapters", "raw"):
        (R81_CACHE / sub).mkdir(parents=True, exist_ok=True)
    R81_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # 1. Re-render Qwen2 550 Stage-2 proposals at 448x448 context_scale=1.8, min_side=96.0
    r77_q2 = json.loads((R77_INPUTS / "r77_q2_s2_inputs_only.json").read_text(encoding="utf-8"))
    r76_q2 = json.loads((R76_CORPUS / "r76_q2_stage2_inputs_only.json").read_text(encoding="utf-8"))
    assert r77_q2.get("gt_included") is False and r76_q2.get("gt_included") is False

    raw_props: List[Dict[str, Any]] = []
    for p in r77_q2["proposals"]:
        raw_props.append(dict(p))
    for p in r76_q2["proposals"]:
        item = dict(p)
        item["side_id"] = "s20_front"
        item["board_id"] = "s20"
        raw_props.append(item)
    assert len(raw_props) == 550, f"Expected 550 Qwen2 proposals, got {len(raw_props)}"

    by_side: Dict[str, List[Dict[str, Any]]] = {}
    for p in raw_props:
        sid = p["side_id"]
        assert_not_sealed_board(p["board_id"])
        by_side.setdefault(sid, []).append(p)

    rendered_props: List[Dict[str, Any]] = []
    side_counts = Counter()
    for sid in ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"):
        tif_p = SIDE_TIF_MAP[sid]
        assert_not_sealed_path(tif_p)
        assert tif_p.is_file(), f"Missing TIF: {tif_p}"
        out_dir = R81_CACHE / "stage2_crops" / "q2_ctx18" / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for p in by_side.get(sid, []):
                out_png = out_dir / f"{p['crop_id']}.png"
                if not out_png.is_file():
                    crop = render_redbox_crop_aug(
                        board_rgb,
                        p["bbox"],
                        out_size=448,
                        context_scale=1.8,
                        min_side=96.0,
                        aug="orig",
                    )
                    crop.save(out_png, format="PNG")
                rendered_props.append(
                    {
                        "crop_id": p["crop_id"],
                        "side_id": sid,
                        "board_id": p["board_id"],
                        "orig_label": p["orig_label"],
                        "bbox": p["bbox"],
                        "score": p.get("score", 1.0),
                        "image_path": str(out_png),
                        "image_sha256": file_sha256(out_png),
                        "legacy_ctx25_image_path": p["image_path"],
                    }
                )
                side_counts[sid] += 1

    assert len(rendered_props) == 550
    q2_550_out = R81_CACHE / "inputs" / "r81_q2_6board_550_ctx18_inputs_only.json"
    q2_550_out.write_text(
        json.dumps(
            {
                "schema_version": "r81_q2_550_ctx18_inputs_v1",
                "gt_included": False,
                "context_scale": 1.8,
                "min_side": 96.0,
                "crop_size": 448,
                "total": len(rendered_props),
                "by_side": dict(side_counts),
                "proposals": rendered_props,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. Build normalized 101-tile Pareto input JSON (s4_front 66 + s20_front 35)
    r77_boards = json.loads((R77_INPUTS / "r77_5board_t768_inputs_only.json").read_text(encoding="utf-8"))
    assert r77_boards.get("gt_included") is False
    s4_doc = [b for b in r77_boards["boards"] if b["side_id"] == "s4_front"][0]

    r70_doc = json.loads(R70_INPUTS.read_text(encoding="utf-8"))
    assert r70_doc.get("gt_included") is False
    s20_doc = r70_doc["s20_front_t768"]

    pareto_tiles: List[Dict[str, Any]] = []
    for t in s4_doc["tiles"]:
        ip = Path(t["image_path"])
        assert_not_sealed_board("s4")
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == t["image_sha256"]
        pareto_tiles.append(
            {
                "side_id": "s4_front",
                "board_id": "s4",
                "family_id": s4_doc["family_id"],
                "tif_path": str(SIDE_TIF_MAP["s4_front"]),
                "tile_index": int(t["tile_index"]),
                "tile_spec": dict(t["tile_spec"]),
                "image_path": str(ip),
                "image_sha256": t["image_sha256"],
            }
        )

    for t in s20_doc["tiles"]:
        ip = Path(t["image_path"])
        assert_not_sealed_board("s20")
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == t["image_sha256"]
        pareto_tiles.append(
            {
                "side_id": "s20_front",
                "board_id": "s20",
                "family_id": s20_doc["family_id"],
                "tif_path": str(SIDE_TIF_MAP["s20_front"]),
                "tile_index": int(t["tile_index"]),
                "tile_spec": {k: t[k] for k in TILE_SPEC_KEYS},
                "image_path": str(ip),
                "image_sha256": t["image_sha256"],
            }
        )

    assert len(pareto_tiles) == 101, f"Expected 101 pareto tiles, got {len(pareto_tiles)}"
    pareto_out = R81_CACHE / "inputs" / "r81_pareto_s4_s20_101_inputs_only.json"
    pareto_out.write_text(
        json.dumps(
            {
                "schema_version": "r81_pareto_tiles_v1",
                "gt_included": False,
                "sides": {"s4_front": len(s4_doc["tiles"]), "s20_front": len(s20_doc["tiles"])},
                "total_tiles": len(pareto_tiles),
                "tiles": pareto_tiles,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. Freeze protocol.json
    r80_608 = R80_CORPUS / "r80_6board_608_inputs_only.json"
    r80_train = R80_CORPUS / "crop7_v4_train_1260.json"
    protocol = {
        "schema_version": "r81_protocol_v1",
        "round": "phase1_round81",
        "title": "Calibrated Confidence (AP50/AP75/mAP50-95), Batched Efficiency & Resolution Pareto Frontier, and Symmetric Qwen2 Crop7-v4 Upgrade",
        "status": "FROZEN_PRE_EXECUTION",
        "gt_read_during_prepare": False,
        "frozen_inputs": {
            "q3_608_proposals": {"path": str(r80_608), "sha256": file_sha256(r80_608)},
            "crop7_v4_train_1260": {"path": str(r80_train), "sha256": file_sha256(r80_train)},
            "q2_550_ctx18_proposals": {"path": str(q2_550_out), "sha256": file_sha256(q2_550_out)},
            "pareto_s4_s20_101_tiles": {"path": str(pareto_out), "sha256": file_sha256(pareto_out)},
        },
        "frozen_adapters": {
            "qwen3_s1_600": str(R75_ADAPTERS / "qwen3_s1_600"),
            "qwen3_crop7_v4_s101": str(R80_ADAPTERS / "qwen3_crop7_v4_s101"),
            "qwen2_s1_600": str(R76_ADAPTERS / "qwen2_s1_600"),
        },
        "tracks": {
            "track_a": "Qwen3 Stage-2 batch_size=8 left-padded + 7-class restricted softmax confidence on 608 6-board proposals (583 GT)",
            "track_b": "Qwen3 Stage-1 resolution Pareto (512px & 384px vs 768px) + batched Stage-2 on s4_front (66 tiles) + s20_front (35 tiles) = 163 GT",
            "track_c": "Symmetric Qwen2 Crop7-v4 (220 updates on crop7_v4_train_1260.json) + calibrated confidence inference on 550 ctx18 6-board proposals (583 GT)",
        },
        "metrics_preregistered": [
            "AP50",
            "AP75",
            "mAP50-95",
            "confidence_threshold_sweep",
            "ECE_10bin",
            "dual_scorer_micro_f1",
            "macro_f1_6cls",
            "stage2_batch8_speedup",
            "pareto_wall_time_vs_f1",
        ],
        "prep_wall_s": round(time.perf_counter() - t0, 3),
    }
    (R81_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP1_R81_OK q2_crops={len(rendered_props)} pareto_tiles={len(pareto_tiles)} wall={protocol['prep_wall_s']}s")


if __name__ == "__main__":
    main()
