"""Build and freeze Round 71 Table B FICS_DSLR_TRAIN_768 corpus + DeepSeek L1/L2 curriculum."""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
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
    CANONICAL_SIX,
    OVERLAP_DEFAULT,
    PAD_RGB,
    TILE_SIZE_DEFAULT,
    TileSpec,
    compute_board_roi,
    generate_padded_tiles_768,
    render_tile_image,
)

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R69_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213")
R71_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213")
R71_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round71-20261213")

FORBIDDEN_EVAL_BOARDS = FORBIDDEN_SEALED_BOARDS | frozenset({
    "s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31",
})

SEED = 71
RARE_CLASSES = ("inductor", "diode", "transistor")
L1_CLASSES = ("ic", "resistor", "capacitor", "diode")
L2_PRIORITY = ("ic", "diode", "inductor", "transistor", "capacitor", "resistor")
QUADRANTS = ("top-left", "top-right", "bottom-left", "bottom-right")


def load_fics_gt_side(tif_path: Path, csv_path: Path) -> List[Dict[str, Any]]:
    assert_not_sealed_path(tif_path)
    assert_not_sealed_path(csv_path)
    with Image.open(tif_path) as im:
        img_w, img_h = im.size
    gt_boxes: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, start=2):
            raw_type = (row.get("component_type") or "").strip()
            if raw_type not in FICS_RAW_TO_CANONICAL:
                continue
            canon = FICS_RAW_TO_CANONICAL[raw_type]
            _, bbox, _ = parse_component_location(row.get("component_location") or "")
            validate_box_within_image(bbox, img_w, img_h)
            gt_boxes.append({"ann_id": len(gt_boxes) + 1, "label": canon, "bbox": [float(v) for v in bbox]})
    return gt_boxes


def extract_tile_targets(
    ts: TileSpec,
    anns: List[Dict[str, Any]],
    *,
    min_area_frac: float = 0.70,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return (kept >=70%-contained boxes in [0,1000] norm ints + local pixel coords, raw_intersecting_count)."""
    tx1, ty1, tx2, ty2 = float(ts.roi_x1), float(ts.roi_y1), float(ts.roi_x2), float(ts.roi_y2)
    kept: List[Dict[str, Any]] = []
    n_inter = 0
    for a in anns:
        bx1, by1, bx2, by2 = a["bbox"]
        ix1 = max(bx1, tx1)
        iy1 = max(by1, ty1)
        ix2 = min(bx2, tx2)
        iy2 = min(by2, ty2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        n_inter += 1
        orig_area = max(1e-6, (bx2 - bx1) * (by2 - by1))
        inter_area = (ix2 - ix1) * (iy2 - iy1)
        if inter_area / orig_area < min_area_frac:
            continue
        lx1 = ix1 - tx1
        ly1 = iy1 - ty1
        lx2 = ix2 - tx1
        ly2 = iy2 - ty1
        nx1 = max(0, min(1000, int(round((lx1 / ts.tile_size) * 1000.0))))
        ny1 = max(0, min(1000, int(round((ly1 / ts.tile_size) * 1000.0))))
        nx2 = max(0, min(1000, int(round((lx2 / ts.tile_size) * 1000.0))))
        ny2 = max(0, min(1000, int(round((ly2 / ts.tile_size) * 1000.0))))
        if nx2 <= nx1 or ny2 <= ny1:
            continue
        kept.append(
            {
                "label": a["label"],
                "norm_box": [nx1, ny1, nx2, ny2],
                "local_bbox": [lx1, ly1, lx2, ly2],
            }
        )
    kept.sort(key=lambda d: (d["norm_box"][1], d["norm_box"][0], d["label"]))
    return kept, n_inter


def _quadrant_of_box(local_box: List[float], tile_size: int = 768, margin: float = 20.0) -> Optional[str]:
    x1, y1, x2, y2 = local_box
    half = tile_size / 2.0
    if x2 <= half - margin:
        lr = "left"
    elif x1 >= half + margin:
        lr = "right"
    else:
        return None
    if y2 <= half - margin:
        tb = "top"
    elif y1 >= half + margin:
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
    rng = random.Random(SEED)
    R71_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tiles_dir = R71_CACHE / "train_corpus" / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    split_reg = json.loads((R69_ARTIFACTS / "dslr_split_registry_r69.json").read_text(encoding="utf-8"))
    dev_fams = {x["family_id"] for x in split_reg["splits"]["DSLR_DEV_6FAM"]}
    res_fams = {x["family_id"] for x in split_reg["splits"]["DSLR_CLEAN_RESERVE_UNEXPOSED"]}

    train_entries = [
        e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e["r68_role"] == "train_pool"
    ]
    assert len(train_entries) == 19, f"Expected 19 pure train_pool sides, got {len(train_entries)}"

    for e in train_entries:
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_EVAL_BOARDS, f"Leaked forbidden board {e['board_id']}"
        assert e["family_id"] not in dev_fams, f"Family leakage into DEV: {e['family_id']}"
        assert e["family_id"] not in res_fams, f"Family leakage into RESERVE: {e['family_id']}"

    # Index all tiles across the 19 train sides (in-memory only until selected for rendering)
    all_tile_recs: List[Dict[str, Any]] = []
    side_tif_map: Dict[str, Path] = {}
    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        tif_p = Path(e["tif_path"])
        csv_p = Path(e["csv_path"])
        side_tif_map[sid] = tif_p
        roi_info = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)
        t_specs, _ = generate_padded_tiles_768(
            roi_info["roi_box"], tile_size=TILE_SIZE_DEFAULT, overlap=OVERLAP_DEFAULT
        )
        anns = load_fics_gt_side(tif_p, csv_p)
        for ts in t_specs:
            kept, n_inter = extract_tile_targets(ts, anns, min_area_frac=0.70)
            # Also track raw intersecting classes strictly for negative purity & L2
            inter_boxes: List[Dict[str, Any]] = []
            tx1, ty1, tx2, ty2 = float(ts.roi_x1), float(ts.roi_y1), float(ts.roi_x2), float(ts.roi_y2)
            for a in anns:
                bx1, by1, bx2, by2 = a["bbox"]
                if min(bx2, tx2) > max(bx1, tx1) and min(by2, ty2) > max(by1, ty1):
                    inter_boxes.append(
                        {"label": a["label"], "local_bbox": [bx1 - tx1, by1 - ty1, bx2 - tx1, by2 - ty1]}
                    )
            all_tile_recs.append(
                {
                    "tile_uid": f"{sid}_T{ts.tile_index:03d}",
                    "side_id": sid,
                    "board_id": e["board_id"],
                    "family_id": e["family_id"],
                    "tile_spec": ts,
                    "kept_targets": kept,
                    "n_inter": n_inter,
                    "inter_boxes": inter_boxes,
                    "classes_kept": Counter(x["label"] for x in kept),
                    "classes_inter": Counter(x["label"] for x in inter_boxes),
                }
            )

    # Helper to render needed tiles lazily by side_id (opens each huge TIF at most once!)
    needed_renders: Dict[str, TileSpec] = {}
    rendered_paths: Dict[str, Tuple[str, str]] = {}

    def queue_render(rec: Dict[str, Any]) -> None:
        needed_renders[rec["tile_uid"]] = rec["tile_spec"]

    # --- A) Select Table B Shared 240-Tile SFT Split ---
    rare_pool = [
        r for r in all_tile_recs
        if any(r["classes_kept"].get(c, 0) > 0 for c in RARE_CLASSES)
    ]
    rng.shuffle(rare_pool)
    sel_rare = rare_pool[: min(120, len(rare_pool))]
    sel_uids = {r["tile_uid"] for r in sel_rare}

    # Empty strict-0 intersecting tiles (24 tiles balanced across sides)
    empty_pool = [r for r in all_tile_recs if r["n_inter"] == 0 and r["tile_uid"] not in sel_uids]
    rng.shuffle(empty_pool)
    sel_empty = empty_pool[:24]
    sel_uids.update(r["tile_uid"] for r in sel_empty)

    # Multi-class non-empty diverse fill across 7 families to reach 240
    needed_fill = 240 - len(sel_rare) - len(sel_empty)
    other_pool = [r for r in all_tile_recs if len(r["kept_targets"]) >= 1 and r["tile_uid"] not in sel_uids]
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for r in other_pool:
        by_fam.setdefault(r["family_id"], []).append(r)
    for fam in by_fam:
        rng.shuffle(by_fam[fam])

    sel_fill: List[Dict[str, Any]] = []
    fam_keys = sorted(by_fam.keys())
    fi = 0
    while len(sel_fill) < needed_fill and any(by_fam[k] for k in fam_keys):
        fk = fam_keys[fi % len(fam_keys)]
        if by_fam[fk]:
            pick = by_fam[fk].pop()
            sel_fill.append(pick)
            sel_uids.add(pick["tile_uid"])
        fi += 1

    tableB_tiles = sel_rare + sel_fill + sel_empty
    assert len(tableB_tiles) == 240, f"Expected 240 Table B tiles, got {len(tableB_tiles)}"
    for r in tableB_tiles:
        queue_render(r)

    # --- B) Select DeepSeek L1 Presence (256 queries: 30 pos + 30 strict neg per 4 classes + 16 blank) ---
    l1_specs: List[Dict[str, Any]] = []
    for cls in L1_CLASSES:
        pos_cands = [
            r for r in all_tile_recs
            if r["classes_kept"].get(cls, 0) >= 1 and r["classes_kept"].get(cls, 0) == r["classes_inter"].get(cls, 0)
        ]
        # Prefer non-empty tiles without target class for crisp negatives
        neg_nonempty = [
            r for r in all_tile_recs
            if r["classes_inter"].get(cls, 0) == 0 and len(r["kept_targets"]) >= 1
        ]
        neg_empty = [
            r for r in all_tile_recs
            if r["classes_inter"].get(cls, 0) == 0 and len(r["kept_targets"]) == 0
        ]
        rng.shuffle(pos_cands)
        rng.shuffle(neg_nonempty)
        rng.shuffle(neg_empty)
        neg_cands = neg_nonempty + neg_empty
        assert len(pos_cands) >= 30 and len(neg_cands) >= 30, f"L1 insufficient for {cls}"

        for k, r in enumerate(pos_cands[:30]):
            queue_render(r)
            l1_specs.append({
                "sample_id": f"DS_TR_L1__{cls}__pos_{k+1:02d}",
                "stage": "L1_presence", "target_class": cls, "tile_uid": r["tile_uid"],
                "expected": "Yes", "is_blank": False,
            })
        for k, r in enumerate(neg_cands[:30]):
            queue_render(r)
            l1_specs.append({
                "sample_id": f"DS_TR_L1__{cls}__neg_{k+1:02d}",
                "stage": "L1_presence", "target_class": cls, "tile_uid": r["tile_uid"],
                "expected": "No", "is_blank": False,
            })
        for b_i in range(4):
            l1_specs.append({
                "sample_id": f"DS_TR_L1__{cls}__blank_{b_i+1}",
                "stage": "L1_presence", "target_class": cls, "tile_uid": "__BLANK__",
                "expected": "No", "is_blank": True,
            })

    # --- C) Select DeepSeek L2 Single-Quadrant Localization (up to 60 source tiles x 3 flips + 24 blank) ---
    l2_by_quad: Dict[str, List[Tuple[Dict[str, Any], str, str]]] = {q: [] for q in QUADRANTS}
    seen_l2_uid = set()
    for target_cls in L2_PRIORITY:
        for r in all_tile_recs:
            if r["tile_uid"] in seen_l2_uid:
                continue
            inter_c = [x for x in r["inter_boxes"] if x["label"] == target_cls]
            kept_c = [x for x in r["kept_targets"] if x["label"] == target_cls]
            if not inter_c or len(kept_c) != len(inter_c):
                continue
            qs = [_quadrant_of_box(x["local_bbox"], TILE_SIZE_DEFAULT, margin=20.0) for x in kept_c]
            if any(q is None for q in qs):
                continue
            uniq_q = set(qs)
            if len(uniq_q) != 1:
                continue
            q0 = qs[0]
            seen_l2_uid.add(r["tile_uid"])
            l2_by_quad[q0].append((r, target_cls, q0))

    for q in QUADRANTS:
        rng.shuffle(l2_by_quad[q])
    selected_l2_src: List[Tuple[Dict[str, Any], str, str]] = []
    # Balance up to 15 source tiles per quadrant -> up to 60 total (x3 = 180 samples)
    for q in QUADRANTS:
        selected_l2_src.extend(l2_by_quad[q][:15])
    assert len(selected_l2_src) >= 10, f"Too few L2 single-quadrant tiles: {len(selected_l2_src)}"
    for r, _, _ in selected_l2_src:
        queue_render(r)

    # Render all queued base tiles once per TIF
    by_side_render: Dict[str, List[Tuple[str, TileSpec]]] = {}
    for uid, ts in needed_renders.items():
        sid = uid.rsplit("_T", 1)[0]
        by_side_render.setdefault(sid, []).append((uid, ts))

    for sid, items in sorted(by_side_render.items()):
        with Image.open(side_tif_map[sid]) as im:
            rgb = im.convert("RGB")
            for uid, ts in items:
                out_p = tiles_dir / f"{uid}.png"
                render_tile_image(rgb, ts, pad_rgb=PAD_RGB).save(out_p)
                rendered_paths[uid] = (str(out_p), file_sha256(out_p))

    blank_p = tiles_dir / "blank_gray_768.png"
    Image.new("RGB", (TILE_SIZE_DEFAULT, TILE_SIZE_DEFAULT), PAD_RGB).save(blank_p)
    blank_sha = file_sha256(blank_p)
    rendered_paths["__BLANK__"] = (str(blank_p), blank_sha)

    # Save Table B 240-tile corpus
    tableB_records: List[Dict[str, Any]] = []
    tableB_class_counts: Counter[str] = Counter()
    tableB_fam_counts: Counter[str] = Counter()
    for r in tableB_tiles:
        p_str, p_sha = rendered_paths[r["tile_uid"]]
        targets = [{"label": x["label"], "bbox_norm1000": x["norm_box"]} for x in r["kept_targets"]]
        for t in targets:
            tableB_class_counts[t["label"]] += 1
        tableB_fam_counts[r["family_id"]] += 1
        tableB_records.append({
            "tile_uid": r["tile_uid"],
            "side_id": r["side_id"],
            "board_id": r["board_id"],
            "family_id": r["family_id"],
            "image_path": p_str,
            "image_sha256": p_sha,
            "target_count": len(targets),
            "targets": targets,
        })

    tableB_path = R71_CACHE / "train_corpus" / "tableB_train_sft_240.json"
    tableB_path.write_text(
        json.dumps({"schema_version": "r71_tableB_sft_240_v1", "seed": SEED, "tiles": tableB_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Save DeepSeek L1 + L2 curriculum corpus (with hflip/vflip PNGs saved cleanly)
    ds_curriculum: List[Dict[str, Any]] = []
    l1_tpl = "Does this PCB image contain any {cls}? Answer with a single word: Yes or No."
    l2_tpl = "In which quadrant is the {cls} located? Answer strictly one of: top-left, top-right, bottom-left, bottom-right, or none."

    for item in l1_specs:
        p_str, p_sha = rendered_paths[item["tile_uid"]]
        ds_curriculum.append({
            "sample_id": item["sample_id"],
            "stage": "L1_presence",
            "target_class": item["target_class"],
            "image_path": p_str,
            "image_sha256": p_sha,
            "prompt": l1_tpl.format(cls=item["target_class"]),
            "target_text": item["expected"],
        })

    l2_quad_counts: Counter[str] = Counter()
    for idx_s, (r, t_cls, orig_q) in enumerate(selected_l2_src):
        orig_p_str, orig_sha = rendered_paths[r["tile_uid"]]
        with Image.open(orig_p_str) as im:
            rgb_t = im.convert("RGB")
            hf_p = tiles_dir / f"l2_{r['tile_uid']}_{t_cls}_hflip.png"
            vf_p = tiles_dir / f"l2_{r['tile_uid']}_{t_cls}_vflip.png"
            rgb_t.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(hf_p)
            rgb_t.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(vf_p)
        variants = [
            ("orig", orig_q, orig_p_str, orig_sha),
            ("hflip", _flip_quadrant(orig_q, "hflip"), str(hf_p), file_sha256(hf_p)),
            ("vflip", _flip_quadrant(orig_q, "vflip"), str(vf_p), file_sha256(vf_p)),
        ]
        for var_name, q_exp, vp, vsha in variants:
            l2_quad_counts[q_exp] += 1
            ds_curriculum.append({
                "sample_id": f"DS_TR_L2_{idx_s+1:02d}_{r['tile_uid']}_{t_cls}__{var_name}",
                "stage": "L2_quadrant",
                "target_class": t_cls,
                "image_path": vp,
                "image_sha256": vsha,
                "prompt": l2_tpl.format(cls=t_cls),
                "target_text": q_exp,
            })

    for cls in L1_CLASSES:
        for b_i in range(6):
            l2_quad_counts["none"] += 1
            ds_curriculum.append({
                "sample_id": f"DS_TR_L2__{cls}__blank_{b_i+1}",
                "stage": "L2_quadrant",
                "target_class": cls,
                "image_path": str(blank_p),
                "image_sha256": blank_sha,
                "prompt": l2_tpl.format(cls=cls),
                "target_text": "none",
            })

    ds_cur_path = R71_CACHE / "train_corpus" / "deepseek_l1_l2_train.json"
    ds_cur_path.write_text(
        json.dumps({"schema_version": "r71_deepseek_l1_l2_v1", "seed": SEED, "samples": ds_curriculum}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = {
        "schema_version": "r71_train_corpus_summary_v1",
        "pure_train_sides": len(train_entries),
        "pure_train_families": sorted({e["family_id"] for e in train_entries}),
        "tableB_240": {
            "total_tiles": len(tableB_records),
            "rare_tiles": len(sel_rare),
            "empty_tiles": len(sel_empty),
            "fill_tiles": len(sel_fill),
            "total_boxes": sum(tableB_class_counts.values()),
            "per_class_boxes": dict(tableB_class_counts),
            "per_family_tiles": dict(tableB_fam_counts),
            "json_sha256": file_sha256(tableB_path),
        },
        "deepseek_l1_l2": {
            "total_samples": len(ds_curriculum),
            "l1_count": len(l1_specs),
            "l2_source_tiles": len(selected_l2_src),
            "l2_total_count": len(ds_curriculum) - len(l1_specs),
            "l2_target_quadrant_hist": dict(l2_quad_counts),
            "json_sha256": file_sha256(ds_cur_path),
        },
    }
    (R71_ARTIFACTS / "train_corpus_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "schema_version": "r71_protocol_v1",
        "round": "phase1_round71",
        "track": "DSLR_TableB_Init_DeepSeek_L1L2_And_Qwen2_NativeSFT",
        "hypotheses": {
            "H1_DeepSeek_Aligner": "Unfreezing DeepSeek-VL aligner (lr=1e-4) alongside LLM LoRA (lr=2e-4) improves unseen-family L1 balanced acc & L2 3-way flip consistency over LLM-LoRA alone.",
            "H2_Qwen2_NativeSFT": "2 epochs of native-tag SFT (4-bit LLM LoRA + BF16 visual.merger) on 240 FICS_TRAIN_POOL tiles breaks R69's 1-box-6-labels collapse and beats R69 base Qwen2 T_768 (5/111, F1=0.0543) on unseen s20_front.",
        },
        "sealed_holdout_protection": {"forbidden_boards": sorted(FORBIDDEN_EVAL_BOARDS), "sealed_opened": False},
        "artifacts": {
            "tableB_train_sft_240": str(tableB_path),
            "deepseek_l1_l2_train": str(ds_cur_path),
        },
    }
    (R71_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"STEP1_R71_CORPUS_OK tableB_tiles={len(tableB_records)} rare={len(sel_rare)} empty={len(sel_empty)} "
        f"boxes={dict(tableB_class_counts)} ds_l1={len(l1_specs)} ds_l2={len(ds_curriculum)-len(l1_specs)} l2_src={len(selected_l2_src)}"
    )


if __name__ == "__main__":
    main()
