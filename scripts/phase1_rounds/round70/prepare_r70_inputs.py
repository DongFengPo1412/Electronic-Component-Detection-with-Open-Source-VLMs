"""Prepare GT-free Round 70 inputs (Table A 6-board W_roi, s20_front T_768, DeepSeek L1/L2 probes) + sealed GT + protocol.json."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R70_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path
from dual_scorers_r68 import file_sha256
from pcb_vlm.data.fics_dslr import (
    FICS_RAW_TO_CANONICAL,
    parse_component_location,
    validate_box_within_image,
)
from dslr_lib_r70 import (
    PAD_RGB,
    TILE_SIZE_DEFAULT,
    OVERLAP_DEFAULT,
    compute_board_roi,
    generate_padded_tiles_768,
    render_tile_image,
)

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R69_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round69-20261213")
R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")

DEV_6FAM_BOARDS = ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front")
FORBIDDEN_EXTRA = FORBIDDEN_SEALED_BOARDS | frozenset({"s31", "s31_front"})

W_ROI_PROMPTS: Dict[str, str] = {
    "Qwen2-VL-2B-Instruct": (
        "Detect all electronic components in this PCB image across these six classes only: "
        "capacitor, resistor, inductor, diode, transistor, ic. "
        'Output a JSON array only: [{"bbox_2d": [x1, y1, x2, y2], "label": "class_name"}] '
        "with integer coordinates in [0, 1000], or [] if none are visible."
    ),
    "DeepSeek-VL-1.3B-Chat": (
        "Detect all electronic components in this PCB image across these six classes only: "
        "capacitor, resistor, inductor, diode, transistor, ic. "
        'Output a JSON array only: [{"bbox_2d": [x1, y1, x2, y2], "label": "class_name"}] '
        "with integer coordinates in [0, 1000], or [] if none are visible."
    ),
    "Qwen3-VL-2B-Instruct": (
        "Detect all electronic components in this PCB image across these six classes only: "
        "capacitor, resistor, inductor, diode, transistor, ic. "
        'Output a JSON array only: [{"bbox_2d": [x1, y1, x2, y2], "label": "class_name"}] '
        "with integer coordinates in [0, 1000], or [] if none are visible."
    ),
}

COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    'Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: '
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] '
    "with integer coordinates in [0,1000], or [] if none."
)

DEEPSEEK_1SHOT_JSON_PROMPT = (
    "Detect electronic components in this PCB tile (classes: capacitor, resistor, inductor, diode, transistor, ic). "
    "Follow this exact JSON output format:\n"
    'Example: [{"bbox_2d": [120, 340, 210, 405], "label": "resistor"}, '
    '{"bbox_2d": [500, 100, 680, 290], "label": "ic"}]\n'
    "Now analyze the given image and output ONLY a valid JSON array with integer coordinates in [0, 1000], or []:"
)

DEEPSEEK_REFDET_PROMPT = (
    "Detect all electronic components (capacitor, resistor, inductor, diode, transistor, ic) in this PCB image. "
    "Locate each component with grounding tags strictly in this format: "
    "<|ref|>class_name<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|> using integer coordinates in [0,1000]."
)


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


def _tile_local_boxes(
    tile: Dict[str, Any], anns: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (strictly_contained_boxes, partially_intersecting_boxes) in tile pixel coords."""
    tx1, ty1, tx2, ty2 = tile["roi_x1"], tile["roi_y1"], tile["roi_x2"], tile["roi_y2"]
    contained: List[Dict[str, Any]] = []
    intersecting: List[Dict[str, Any]] = []
    for a in anns:
        bx1, by1, bx2, by2 = a["bbox"]
        ix1 = max(bx1, tx1)
        iy1 = max(by1, ty1)
        ix2 = min(bx2, tx2)
        iy2 = min(by2, ty2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        rec = {
            "ann_id": a["ann_id"],
            "label": a["label"],
            "local_bbox": [bx1 - tx1, by1 - ty1, bx2 - tx1, by2 - ty1],
        }
        intersecting.append(rec)
        if bx1 >= tx1 and by1 >= ty1 and bx2 <= tx2 and by2 <= ty2:
            contained.append(rec)
    return contained, intersecting


def _quadrant_of_box(local_box: List[float], tile_size: int = 768, midline_margin: float = 20.0) -> Optional[str]:
    """Return canonical quadrant if whole bbox stays >=margin away from x=384 and y=384."""
    x1, y1, x2, y2 = local_box
    half = tile_size / 2.0
    if x2 <= half - midline_margin:
        lr = "left"
    elif x1 >= half + midline_margin:
        lr = "right"
    else:
        return None
    if y2 <= half - midline_margin:
        tb = "top"
    elif y1 >= half + midline_margin:
        tb = "bottom"
    else:
        return None
    return f"{tb}-{lr}"


def _flip_quadrant(q: str, op: str) -> str:
    tb, lr = q.split("-")
    if op == "hflip":
        lr = "right" if lr == "left" else "left"
    elif op == "vflip":
        tb = "bottom" if tb == "top" else "top"
    return f"{tb}-{lr}"


def main() -> None:
    R70_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    images_dir = R70_CACHE / "images"
    sealed_dir = R70_CACHE / "sealed_gt"
    images_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    idx_data = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    by_side = {e["side_id"]: e for e in idx_data["local_non_sealed_fics_dslr_whole_boards"]}

    # Guard against forbidden boards & reserve s31
    for sid in DEV_6FAM_BOARDS:
        assert sid not in FORBIDDEN_EXTRA
        assert_not_sealed_board(by_side[sid]["board_id"])

    # 1. Export W_roi PNGs and GT for all 6 DSLR_DEV_6FAM boards
    w_roi_inputs: List[Dict[str, Any]] = []
    sealed_w_roi_gt: Dict[str, Any] = {}
    board_tile_cache: Dict[str, List[Dict[str, Any]]] = {}

    for sid in DEV_6FAM_BOARDS:
        entry = by_side[sid]
        tif_path = Path(entry["tif_path"])
        csv_path = Path(entry["csv_path"])
        assert_not_sealed_path(tif_path)
        assert_not_sealed_path(csv_path)

        roi_info = compute_board_roi(tif_path, roi_pad=32, white_thresh=248)
        roi_box = roi_info["roi_box"]
        with Image.open(tif_path) as im:
            rgb = im.convert("RGB")
            crop = rgb.crop(tuple(roi_box))
            w_path = images_dir / f"{sid}_whole_roi.png"
            crop.save(w_path)
        w_sha = file_sha256(w_path)

        gt_info = load_fics_gt_side(tif_path, csv_path, roi_box)
        if not gt_info["all_gt_in_roi"]:
            raise AssertionError(f"GT bbox outside ROI on {sid}!")

        w_roi_inputs.append(
            {
                "board_id": entry["board_id"],
                "side_id": sid,
                "family_id": entry["family_id"],
                "image_w": roi_info["image_w"],
                "image_h": roi_info["image_h"],
                "roi_box": roi_box,
                "roi_w": roi_info["roi_w"],
                "roi_h": roi_info["roi_h"],
                "whole_roi_png": str(w_path),
                "whole_roi_sha256": w_sha,
            }
        )
        sealed_w_roi_gt[sid] = {
            "board_id": entry["board_id"],
            "side_id": sid,
            "family_id": entry["family_id"],
            "csv_path": str(csv_path),
            "csv_sha256": file_sha256(csv_path),
            "roi_box": roi_box,
            **gt_info,
        }

    # 2. Load R69 s20_front 35 tiles cleanly (no re-rendering needed, exact SHA-256 preserved)
    r69_inputs = json.loads((R69_CACHE / "dslr_smoke_inputs_only.json").read_text(encoding="utf-8"))
    s20_board = next(b for b in r69_inputs["boards"] if b["side_id"] == "s20_front")
    s20_tiles = s20_board["tiles"]
    s20_anns = sealed_w_roi_gt["s20_front"]["annotations"]
    assert len(s20_tiles) == 35 and len(s20_anns) == 111

    # Rank s20_front tiles by contained GT count for 10-tile DeepSeek prompt sensitivity probe
    tile_stats = []
    for t in s20_tiles:
        contained, intersecting = _tile_local_boxes(t, s20_anns)
        tile_stats.append((len(contained), len(intersecting), t["tile_index"], t, contained, intersecting))
    tile_stats_sorted = sorted(tile_stats, key=lambda x: (-x[0], -x[1], x[2]))
    dense10_indices = sorted([x[2] for x in tile_stats_sorted[:10]])

    s20_t768_inputs = {
        "board_id": s20_board["board_id"],
        "side_id": "s20_front",
        "family_id": s20_board["family_id"],
        "image_w": s20_board["image_w"],
        "image_h": s20_board["image_h"],
        "roi_box": s20_board["roi_box"],
        "tile_size": s20_board["tile_size"],
        "overlap": s20_board["overlap"],
        "stride": s20_board["stride"],
        "tile_count": len(s20_tiles),
        "dense10_tile_indices": dense10_indices,
        "tiles": s20_tiles,
    }

    # 3. Build Blank Gray Control Tile (768x768) once
    blank_path = images_dir / "control_blank_gray_768.png"
    Image.new("RGB", (TILE_SIZE_DEFAULT, TILE_SIZE_DEFAULT), PAD_RGB).save(blank_path)
    blank_sha = file_sha256(blank_path)

    # 4. Build Workstream D — DeepSeek L1 Presence (24 tile + 4 blank = 28 queries)
    l1_classes = ("ic", "resistor", "capacitor", "diode")
    l1_queries: List[Dict[str, Any]] = []
    l1_sealed_gt: Dict[str, Any] = {}

    # Also build helper tiles for s1_front, s2_front, s3_front, s4_front in case any class needs clean negatives or L2 pairs
    def get_tiles_for_side(sid: str) -> List[Dict[str, Any]]:
        if sid == "s20_front":
            return s20_tiles
        if sid in board_tile_cache:
            return board_tile_cache[sid]
        b_info = next(x for x in w_roi_inputs if x["side_id"] == sid)
        tif_p = Path(by_side[sid]["tif_path"])
        t_specs, _ = generate_padded_tiles_768(b_info["roi_box"], tile_size=TILE_SIZE_DEFAULT, overlap=OVERLAP_DEFAULT)
        rendered: List[Dict[str, Any]] = []
        with Image.open(tif_p) as im:
            rgb = im.convert("RGB")
            for ts in t_specs:
                p_out = images_dir / f"{sid}_tile_{ts.tile_index:03d}.png"
                render_tile_image(rgb, ts, pad_rgb=PAD_RGB).save(p_out)
                td = ts.to_dict()
                td["image_path"] = str(p_out)
                td["image_sha256"] = file_sha256(p_out)
                rendered.append(td)
        board_tile_cache[sid] = rendered
        return rendered

    # First check positives and strict negatives in s20_front
    used_l1_pos_tiles: Dict[str, set] = {c: set() for c in l1_classes}
    for cls in l1_classes:
        pos_cands = []
        neg_cands = []
        for _, _, tidx, t, cont, inter in tile_stats:
            cont_c = [x for x in cont if x["label"] == cls]
            inter_c = [x for x in inter if x["label"] == cls]
            if len(cont_c) >= 1 and len(cont_c) == len(inter_c):
                pos_cands.append((len(cont_c), tidx, t, "s20_front"))
            elif len(inter_c) == 0:
                neg_cands.append((len(inter), tidx, t, "s20_front"))  # prefer non-empty PCB tiles without target class

        # Sort positives descending, negatives descending by other-component richness so blank-PCB traps are avoided
        pos_cands.sort(key=lambda x: (-x[0], x[1]))
        neg_cands.sort(key=lambda x: (-x[0], x[1]))
        for k, (_, tidx, t, src_sid) in enumerate(pos_cands[:3]):
            qid = f"L1__{cls}__pos_{k+1}__{src_sid}_T{tidx:03d}"
            l1_queries.append(
                {
                    "query_id": qid,
                    "target_class": cls,
                    "control_type": "real_pcb_tile",
                    "image_path": t["image_path"],
                    "image_sha256": t["image_sha256"],
                }
            )
            l1_sealed_gt[qid] = {"expected": "yes", "target_class": cls, "is_blank_control": False, "source": f"{src_sid}_T{tidx:03d}"}
            used_l1_pos_tiles[cls].add(tidx)

        for k, (_, tidx, t, src_sid) in enumerate(neg_cands[:3]):
            qid = f"L1__{cls}__neg_{k+1}__{src_sid}_T{tidx:03d}"
            l1_queries.append(
                {
                    "query_id": qid,
                    "target_class": cls,
                    "control_type": "real_pcb_tile",
                    "image_path": t["image_path"],
                    "image_sha256": t["image_sha256"],
                }
            )
            l1_sealed_gt[qid] = {"expected": "no", "target_class": cls, "is_blank_control": False, "source": f"{src_sid}_T{tidx:03d}"}

        # Blank gray control for this class
        qid_b = f"L1__{cls}__blank_control"
        l1_queries.append(
            {
                "query_id": qid_b,
                "target_class": cls,
                "control_type": "blank_gray_768",
                "image_path": str(blank_path),
                "image_sha256": blank_sha,
            }
        )
        l1_sealed_gt[qid_b] = {"expected": "no", "target_class": cls, "is_blank_control": True, "source": "blank_gray_768"}

    assert len(l1_queries) == 28, f"Expected 28 L1 queries, got {len(l1_queries)}"

    # 5. Build Workstream D — DeepSeek L2 Quadrant Shift/Flip Probe (8 orig + 8 hflip + 8 vflip + 4 blank = 28 queries)
    l2_pairs_selected: List[Dict[str, Any]] = []
    priority_classes = ("ic", "diode", "inductor", "transistor", "capacitor", "resistor")
    candidate_sides = ("s20_front", "s1_front", "s2_front", "s3_front", "s4_front")

    seen_tile_keys = set()
    for target_cls in priority_classes:
        if len(l2_pairs_selected) >= 8:
            break
        for sid in candidate_sides:
            if len(l2_pairs_selected) >= 8:
                break
            tiles_here = s20_tiles if sid == "s20_front" else None
            # Pre-scan GT without rendering all tiles of s1..s4 unless a valid single-quadrant tile exists!
            b_info = next(x for x in w_roi_inputs if x["side_id"] == sid)
            t_specs, _ = generate_padded_tiles_768(b_info["roi_box"], tile_size=TILE_SIZE_DEFAULT, overlap=OVERLAP_DEFAULT)
            anns_here = sealed_w_roi_gt[sid]["annotations"]
            for ts in t_specs:
                if len(l2_pairs_selected) >= 8:
                    break
                if (sid, ts.tile_index) in seen_tile_keys:
                    continue
                td = ts.to_dict()
                cont, inter = _tile_local_boxes(td, anns_here)
                inter_c = [x for x in inter if x["label"] == target_cls]
                cont_c = [x for x in cont if x["label"] == target_cls]
                if not inter_c or len(cont_c) != len(inter_c):
                    continue
                quads = [_quadrant_of_box(x["local_bbox"], TILE_SIZE_DEFAULT, midline_margin=20.0) for x in cont_c]
                if any(q is None for q in quads):
                    continue
                uniq_q = set(quads)
                if len(uniq_q) != 1:
                    continue
                orig_q = quads[0]
                seen_tile_keys.add((sid, ts.tile_index))
                # Ensure tile image exists
                if sid == "s20_front":
                    orig_path = Path(s20_tiles[ts.tile_index]["image_path"])
                    orig_sha = s20_tiles[ts.tile_index]["image_sha256"]
                else:
                    # Render just this needed tile
                    tif_p = Path(by_side[sid]["tif_path"])
                    with Image.open(tif_p) as im:
                        orig_path = images_dir / f"l2_{sid}_T{ts.tile_index:03d}_orig.png"
                        render_tile_image(im.convert("RGB"), ts, pad_rgb=PAD_RGB).save(orig_path)
                    orig_sha = file_sha256(orig_path)

                with Image.open(orig_path) as tim:
                    rgb_t = tim.convert("RGB")
                    hflip_path = images_dir / f"l2_{sid}_T{ts.tile_index:03d}_{target_cls}_hflip.png"
                    rgb_t.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(hflip_path)
                    vflip_path = images_dir / f"l2_{sid}_T{ts.tile_index:03d}_{target_cls}_vflip.png"
                    rgb_t.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(vflip_path)

                l2_pairs_selected.append(
                    {
                        "pair_id": f"L2_P{len(l2_pairs_selected)+1:02d}_{sid}_T{ts.tile_index:03d}_{target_cls}",
                        "target_class": target_cls,
                        "source_tile": f"{sid}_T{ts.tile_index:03d}",
                        "variants": [
                            ("orig", orig_q, str(orig_path), orig_sha),
                            ("hflip", _flip_quadrant(orig_q, "hflip"), str(hflip_path), file_sha256(hflip_path)),
                            ("vflip", _flip_quadrant(orig_q, "vflip"), str(vflip_path), file_sha256(vflip_path)),
                        ],
                    }
                )

    assert len(l2_pairs_selected) == 8, f"Found only {len(l2_pairs_selected)} single-quadrant tiles"

    l2_queries: List[Dict[str, Any]] = []
    l2_sealed_gt: Dict[str, Any] = {}
    for pinfo in l2_pairs_selected:
        for var_name, expected_q, p_str, p_sha in pinfo["variants"]:
            qid = f"{pinfo['pair_id']}__{var_name}"
            l2_queries.append(
                {
                    "query_id": qid,
                    "pair_id": pinfo["pair_id"],
                    "variant": var_name,
                    "target_class": pinfo["target_class"],
                    "control_type": "real_pcb_tile_or_flip",
                    "image_path": p_str,
                    "image_sha256": p_sha,
                }
            )
            l2_sealed_gt[qid] = {
                "pair_id": pinfo["pair_id"],
                "variant": var_name,
                "target_class": pinfo["target_class"],
                "expected_quadrant": expected_q,
                "is_blank_control": False,
            }

    for cls in l1_classes:
        qid_b = f"L2__{cls}__blank_control"
        l2_queries.append(
            {
                "query_id": qid_b,
                "pair_id": f"L2_BLANK_{cls}",
                "variant": "blank",
                "target_class": cls,
                "control_type": "blank_gray_768",
                "image_path": str(blank_path),
                "image_sha256": blank_sha,
            }
        )
        l2_sealed_gt[qid_b] = {
            "pair_id": f"L2_BLANK_{cls}",
            "variant": "blank",
            "target_class": cls,
            "expected_quadrant": "none",
            "is_blank_control": True,
        }

    # 6. Save GT-free r70_inputs_only.json & sealed_gt/r70_gt_sealed.json & protocol.json
    inputs_only = {
        "schema_version": "r70_inputs_only_v1",
        "gt_included": False,
        "w_roi_6board": w_roi_inputs,
        "s20_front_t768": s20_t768_inputs,
        "deepseek_l1_presence": l1_queries,
        "deepseek_l2_quadrant": l2_queries,
    }
    inputs_only_path = R70_CACHE / "r70_inputs_only.json"
    inputs_only_path.write_text(json.dumps(inputs_only, indent=2, ensure_ascii=False), encoding="utf-8")

    sealed_gt_doc = {
        "schema_version": "r70_gt_sealed_v1",
        "note": "GT sealed during VLM inference; accessed only after pre_gt_lock.json SHA-256 check.",
        "w_roi_6board": sealed_w_roi_gt,
        "s20_front_gt": sealed_w_roi_gt["s20_front"],
        "deepseek_l1_presence": l1_sealed_gt,
        "deepseek_l2_quadrant": l2_sealed_gt,
    }
    sealed_gt_path = sealed_dir / "r70_gt_sealed.json"
    sealed_gt_path.write_text(json.dumps(sealed_gt_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "schema_version": "r70_protocol_v1",
        "round": "phase1_round70",
        "track": "TableA_W_6Board_Calibration_And_DeepSeek_L1_L2",
        "hypotheses": {
            "H1_TableA_W_roi": "Complete all 3 base VLMs on 6-family DSLR_DEV_6FAM W_roi (583 GT, max_new_tokens=1024) for fair Table A W-mode comparison.",
            "H2_Qwen3_Compact1024": "Compact single-line JSON + max_new_tokens=1024 on s20_front T_768 (35 tiles) eliminates R69's 65.7% truncation on s20_front and recovers FN boxes.",
            "H3_Qwen2_576Tok_JSON": "Capping Qwen2 max_pixels=451584 (576 visual tokens matching Qwen3 & DeepSeek) + compact JSON eliminates WDDM shared-memory spill (cutting >40s/tile) and tests whether JSON breaks R69's 1-box-6-labels collapse.",
            "H4_DeepSeek_Boundary": "Establish whether DeepSeek-VL-1.3B-Chat responds to 1-shot JSON / <|ref|><|det|> prompts on 10 dense tiles and quantify its L1 presence & L2 flip-quadrant spatial ceiling.",
        },
        "sealed_holdout_protection": {
            "forbidden_boards": sorted(FORBIDDEN_EXTRA),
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
            }
            for m_name, m_info in idx_data["models_verified"].items()
        },
        "prompts": {
            "w_roi_prompts": W_ROI_PROMPTS,
            "compact_t768_prompt": COMPACT_T768_PROMPT,
            "deepseek_1shot_json": DEEPSEEK_1SHOT_JSON_PROMPT,
            "deepseek_ref_det": DEEPSEEK_REFDET_PROMPT,
            "l1_presence_template": "Does this PCB image contain any {cls}? Answer with a single word: Yes or No.",
            "l2_quadrant_template": "In which quadrant is the {cls} located? Answer strictly one of: top-left, top-right, bottom-left, bottom-right, or none.",
        },
        "call_budgets": {
            "qwen3": {"w_roi": 6, "s20_t768_compact1024": 35, "total": 41},
            "qwen2": {"w_roi": 6, "s20_t768_576tok_json": 35, "total": 41},
            "deepseek": {"w_roi": 6, "dense10_probe": 20, "l1_presence": len(l1_queries), "l2_quadrant": len(l2_queries), "total": 26 + len(l1_queries) + len(l2_queries)},
        },
        "artifacts": {
            "inputs_only_path": str(inputs_only_path),
            "sealed_gt_path": str(sealed_gt_path),
        },
    }
    (R70_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    total_gt_6fam = sum(sealed_w_roi_gt[s]["gt_count"] for s in DEV_6FAM_BOARDS)
    print(
        f"STEP2_R70_OK dev6_gt={total_gt_6fam} s20_tiles={len(s20_tiles)} dense10={dense10_indices} "
        f"l1={len(l1_queries)} l2={len(l2_queries)} total_calls_3models={41 + 41 + 26 + len(l1_queries) + len(l2_queries)}"
    )


if __name__ == "__main__":
    main()
