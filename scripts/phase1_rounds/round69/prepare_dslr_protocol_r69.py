"""Freeze FICS-PCB DSLR splits, export GT-free W/T smoke inputs, and lock R69 protocol.json."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R69_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R69_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path
from dual_scorers_r68 import file_sha256
from pcb_vlm.data.fics_dslr import (
    FICS_RAW_TO_CANONICAL,
    parse_component_location,
    validate_box_within_image,
)
from dslr_tiling_r69 import (
    OVERLAP_DEFAULT,
    PAD_RGB,
    TILE_SIZE_DEFAULT,
    compute_board_roi,
    generate_padded_tiles_768,
    render_tile_image,
)

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R69_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round69-20261213")
R69_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213")

SMOKE_BOARDS = ("s18_front", "s20_front")
DEV_6FAM_BOARDS = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
CLEAN_RESERVE_BOARDS = ("s31_front",)
EXCLUDED_BOARDS = ("s9_front",)

MODEL_PROMPTS: Dict[str, Dict[str, str]] = {
    "Qwen2-VL-2B-Instruct": {
        "prompt": (
            "Detect all electronic components in this PCB image across these six classes only: "
            "capacitor, resistor, inductor, diode, transistor, ic. "
            "Output using Qwen2 grounding tags for every component as "
            "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
            "with integer coordinates in [0, 1000], or output [] if none are visible."
        ),
        "expected_format": "qwen2_native_tags_with_json_fallback",
        "coord_scale": "0_to_1000_on_input_roi_or_tile",
    },
    "DeepSeek-VL-1.3B-Chat": {
        "prompt": (
            "Detect all electronic components in this PCB image across these six classes only: "
            "capacitor, resistor, inductor, diode, transistor, ic. "
            'Output a JSON array only: [{"bbox_2d": [x1, y1, x2, y2], "label": "class_name"}] '
            "with integer coordinates in [0, 1000], or [] if none are visible."
        ),
        "expected_format": "json_array_with_deepseek_ref_det_fallback",
        "coord_scale": "0_to_1000_on_input_roi_or_tile",
    },
    "Qwen3-VL-2B-Instruct": {
        "prompt": (
            "Detect all electronic components in this PCB image across these six classes only: "
            "capacitor, resistor, inductor, diode, transistor, ic. "
            'Output a JSON array only: [{"bbox_2d": [x1, y1, x2, y2], "label": "class_name"}] '
            "with integer coordinates in [0, 1000], or [] if none are visible."
        ),
        "expected_format": "json_array",
        "coord_scale": "0_to_1000_on_input_roi_or_tile",
    },
}


def load_fics_gt_side(tif_path: Path, csv_path: Path, roi_box: List[int]) -> Dict[str, Any]:
    assert_not_sealed_path(tif_path)
    assert_not_sealed_path(csv_path)
    with Image.open(tif_path) as im:
        img_w, img_h = im.size
    rx1, ry1, rx2, ry2 = roi_box
    gt_boxes: List[Dict[str, Any]] = []
    per_class: Counter[str] = Counter()
    all_in_roi = True
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, start=2):
            raw_type = (row.get("component_type") or "").strip()
            if raw_type not in FICS_RAW_TO_CANONICAL:
                continue
            canon = FICS_RAW_TO_CANONICAL[raw_type]
            _, bbox, note = parse_component_location(row.get("component_location") or "")
            validate_box_within_image(bbox, img_w, img_h)
            in_roi = bbox[0] >= rx1 and bbox[1] >= ry1 and bbox[2] <= rx2 and bbox[3] <= ry2
            if not in_roi:
                all_in_roi = False
            per_class[canon] += 1
            gt_boxes.append(
                {
                    "ann_id": len(gt_boxes) + 1,
                    "csv_row": row_idx,
                    "label": canon,
                    "bbox": [round(float(v), 3) for v in bbox],
                    "note": note,
                    "in_roi": in_roi,
                }
            )
    return {
        "image_w": img_w,
        "image_h": img_h,
        "gt_count": len(gt_boxes),
        "per_class": dict(per_class),
        "all_gt_in_roi": all_in_roi,
        "annotations": gt_boxes,
    }


def main() -> None:
    R69_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    images_dir = R69_CACHE / "images"
    sealed_gt_dir = R69_CACHE / "sealed_gt"
    images_dir.mkdir(parents=True, exist_ok=True)
    sealed_gt_dir.mkdir(parents=True, exist_ok=True)

    index_path = R68_ARTIFACTS / "historical_3model_index.json"
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))
    fics_entries: List[Dict[str, Any]] = idx_data["local_non_sealed_fics_dslr_whole_boards"]
    by_side: Dict[str, Dict[str, Any]] = {}
    for entry in fics_entries:
        assert_not_sealed_board(entry["board_id"])
        assert_not_sealed_path(entry["tif_path"])
        assert_not_sealed_path(entry["csv_path"])
        by_side[entry["side_id"]] = entry

    # Partition into disjoint physical-family splits
    split_assignments: Dict[str, List[Dict[str, Any]]] = {
        "DSLR_DEV_6FAM": [],
        "DSLR_DEV_AUX_SAME_FAMILY": [],
        "DSLR_CLEAN_RESERVE_UNEXPOSED": [],
        "EXCLUDED_WACV_OVERLAP": [],
        "FICS_TRAIN_AND_KINSHIP_POOL": [],
    }
    fam_to_split: Dict[str, str] = {}

    for side_id, entry in sorted(by_side.items()):
        fam = entry["family_id"]
        if side_id in DEV_6FAM_BOARDS:
            bucket = "DSLR_DEV_6FAM"
        elif side_id == "s2_back":
            bucket = "DSLR_DEV_AUX_SAME_FAMILY"
        elif side_id in CLEAN_RESERVE_BOARDS:
            bucket = "DSLR_CLEAN_RESERVE_UNEXPOSED"
        elif side_id in EXCLUDED_BOARDS:
            bucket = "EXCLUDED_WACV_OVERLAP"
        else:
            bucket = "FICS_TRAIN_AND_KINSHIP_POOL"

        # Physical-family leakage guard between DEV vs TRAIN vs CLEAN_RESERVE
        norm_bucket = "DSLR_DEV" if bucket.startswith("DSLR_DEV") else bucket
        if fam in fam_to_split and fam_to_split[fam] != norm_bucket:
            raise AssertionError(
                f"Physical family leakage for {fam} ({side_id}): {fam_to_split[fam]} vs {norm_bucket}"
            )
        fam_to_split[fam] = norm_bucket
        split_assignments[bucket].append(
            {
                "board_id": entry["board_id"],
                "side_id": side_id,
                "family_id": fam,
                "r68_role": entry["r68_role"],
                "gt_6class_total": entry["gt_6class_total"],
                "per_class": entry["per_class"],
                "smoke_role": (
                    "legacy_s18_smoke_anchor_base_zeroshot_only"
                    if side_id == "s18_front"
                    else ("dev_6fam_dense_smoke" if side_id == "s20_front" else None)
                ),
            }
        )

    split_registry = {
        "schema_version": "r69_dslr_split_registry_v1",
        "forbidden_sealed_boards_untouched": sorted(FORBIDDEN_SEALED_BOARDS),
        "physical_family_disjointness_verified": True,
        "physical_family_count_by_split": {
            "DSLR_DEV_6FAM": len({x["family_id"] for x in split_assignments["DSLR_DEV_6FAM"]}),
            "DSLR_CLEAN_RESERVE_UNEXPOSED": len(
                {x["family_id"] for x in split_assignments["DSLR_CLEAN_RESERVE_UNEXPOSED"]}
            ),
            "FICS_TRAIN_AND_KINSHIP_POOL": len(
                {x["family_id"] for x in split_assignments["FICS_TRAIN_AND_KINSHIP_POOL"]}
            ),
            "EXCLUDED_WACV_OVERLAP": len(
                {x["family_id"] for x in split_assignments["EXCLUDED_WACV_OVERLAP"]}
            ),
        },
        "dslr_smoke_2board": [
            {"side_id": s, "family_id": by_side[s]["family_id"], "gt_6class_total": by_side[s]["gt_6class_total"]}
            for s in SMOKE_BOARDS
        ],
        "splits": split_assignments,
    }
    split_reg_path = R69_ARTIFACTS / "dslr_split_registry_r69.json"
    split_reg_path.write_text(json.dumps(split_registry, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export GT-free smoke inputs + sealed GT for s18_front and s20_front
    smoke_inputs_boards: List[Dict[str, Any]] = []
    sealed_gt_boards: Dict[str, Any] = {}

    for side_id in SMOKE_BOARDS:
        entry = by_side[side_id]
        tif_path = Path(entry["tif_path"])
        csv_path = Path(entry["csv_path"])
        assert tif_path.is_file() and csv_path.is_file()

        roi_info = compute_board_roi(tif_path, roi_pad=32, white_thresh=248)
        roi_box = roi_info["roi_box"]
        tiles, stride = generate_padded_tiles_768(
            roi_box, tile_size=TILE_SIZE_DEFAULT, overlap=OVERLAP_DEFAULT
        )

        # Save whole-ROI image and tiles
        with Image.open(tif_path) as im:
            rgb = im.convert("RGB")
            w_roi_crop = rgb.crop(tuple(roi_box))
            w_path = images_dir / f"{side_id}_whole_roi.png"
            w_roi_crop.save(w_path)
            w_sha = file_sha256(w_path)

            tile_entries: List[Dict[str, Any]] = []
            for t in tiles:
                t_img = render_tile_image(rgb, t, pad_rgb=PAD_RGB)
                t_path = images_dir / f"{side_id}_tile_{t.tile_index:03d}.png"
                t_img.save(t_path)
                t_dict = t.to_dict()
                t_dict["image_path"] = str(t_path)
                t_dict["image_sha256"] = file_sha256(t_path)
                tile_entries.append(t_dict)

        smoke_inputs_boards.append(
            {
                "board_id": entry["board_id"],
                "side_id": side_id,
                "family_id": entry["family_id"],
                "source_tif": str(tif_path),
                "source_tif_sha256": file_sha256(tif_path),
                "image_w": roi_info["image_w"],
                "image_h": roi_info["image_h"],
                "roi_box": roi_box,
                "roi_w": roi_info["roi_w"],
                "roi_h": roi_info["roi_h"],
                "whole_roi_png": str(w_path),
                "whole_roi_sha256": w_sha,
                "tile_size": TILE_SIZE_DEFAULT,
                "overlap": OVERLAP_DEFAULT,
                "stride": stride,
                "tile_count": len(tile_entries),
                "tiles": tile_entries,
            }
        )

        gt_info = load_fics_gt_side(tif_path, csv_path, roi_box)
        if not gt_info["all_gt_in_roi"]:
            raise AssertionError(f"GT bbox outside ROI on {side_id}!")
        sealed_gt_boards[side_id] = {
            "board_id": entry["board_id"],
            "side_id": side_id,
            "family_id": entry["family_id"],
            "csv_path": str(csv_path),
            "csv_sha256": file_sha256(csv_path),
            "roi_box": roi_box,
            **gt_info,
        }

    inputs_only_path = R69_CACHE / "dslr_smoke_inputs_only.json"
    inputs_only_path.write_text(
        json.dumps(
            {
                "schema_version": "r69_dslr_smoke_inputs_only_v1",
                "gt_included": False,
                "boards": smoke_inputs_boards,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sealed_gt_path = sealed_gt_dir / "r69_dslr_smoke_gt_sealed.json"
    sealed_gt_path.write_text(
        json.dumps(
            {
                "schema_version": "r69_dslr_smoke_gt_sealed_v1",
                "note": "GT sealed during VLM inference; read only after pre_gt_lock.json SHA-256 verification.",
                "boards": sealed_gt_boards,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    total_tiles = sum(b["tile_count"] for b in smoke_inputs_boards)
    total_w = len(smoke_inputs_boards)
    calls_per_model = total_w + total_tiles

    protocol = {
        "schema_version": "r69_protocol_v1",
        "round": "phase1_round69",
        "track": "DSLR_TableA_Smoke_And_Calibration",
        "objective": "Establish identical hardware/env W & T FICS-PCB DSLR smoke baseline across Qwen2-VL-2B-Instruct, DeepSeek-VL-1.3B-Chat, and Qwen3-VL-2B-Instruct (base BF16 checkpoints), verify dual-scorer agreement, and calibrate R70 Table A + Table B budgets.",
        "sealed_holdout_protection": {
            "forbidden_boards": sorted(FORBIDDEN_SEALED_BOARDS),
            "sealed_opened": False,
        },
        "models": {
            m_name: {
                "hf_id": m_info["hf_id"],
                "snapshot_dir": m_info["dir"],
                "overlay": m_info["overlay"],
                "runtime_transformers": m_info["runtime_transformers"],
                "dtype": "bfloat16",
                "weight_shards": m_info["weight_shards"],
                "prompt": MODEL_PROMPTS[m_name]["prompt"],
                "expected_format": MODEL_PROMPTS[m_name]["expected_format"],
            }
            for m_name, m_info in idx_data["models_verified"].items()
        },
        "modes": {
            "W": {
                "description": "Single whole foreground-ROI image pass (RGB < 248 + 32px pad)",
                "roi_pad": 32,
                "white_thresh": 248,
            },
            "T": {
                "description": "Fixed 768x768 grid tiling across foreground ROI with 20% overlap, gray edge pad, midline ownership, same-class NMS",
                "tile_size": TILE_SIZE_DEFAULT,
                "overlap": OVERLAP_DEFAULT,
                "stride": 614,
                "pad_rgb": list(PAD_RGB),
                "midline_ownership": "left_closed_right_open",
                "nms_iou_thresh": 0.50,
            },
        },
        "generation_config": {
            "do_sample": False,
            "max_new_tokens": 512,
            "temperature": None,
            "seed": 69,
            "process_isolation": "separate_subprocess_per_model",
            "hf_offline": True,
        },
        "smoke_scope": {
            "boards": list(SMOKE_BOARDS),
            "per_board": {
                b["side_id"]: {
                    "roi_w": b["roi_w"],
                    "roi_h": b["roi_h"],
                    "w_calls": 1,
                    "t_calls": b["tile_count"],
                    "gt_count": sealed_gt_boards[b["side_id"]]["gt_count"],
                    "all_gt_in_roi": sealed_gt_boards[b["side_id"]]["all_gt_in_roi"],
                }
                for b in smoke_inputs_boards
            },
            "calls_per_model": calls_per_model,
            "total_calls_3_models": calls_per_model * 3,
        },
        "artifacts": {
            "split_registry_path": str(split_reg_path),
            "inputs_only_path": str(inputs_only_path),
            "sealed_gt_path": str(sealed_gt_path),
        },
        "r70_decision_criteria": {
            "table_a_6board_scope": list(DEV_6FAM_BOARDS),
            "dual_scorer_exact_match_required": True,
            "truncation_budget_review_threshold": 0.15,
            "max_projected_table_a_wall_hours": 1.5,
        },
    }
    protocol_path = R69_ARTIFACTS / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"STEP2_OK smoke_boards={len(smoke_inputs_boards)} calls_per_model={calls_per_model} "
        f"s18_gt={sealed_gt_boards['s18_front']['gt_count']} s20_gt={sealed_gt_boards['s20_front']['gt_count']} "
        f"dev_6fam={len(split_assignments['DSLR_DEV_6FAM'])} reserve={len(split_assignments['DSLR_CLEAN_RESERVE_UNEXPOSED'])}"
    )


if __name__ == "__main__":
    main()
