"""Prepare Round 75 corpora:
1. ds_sub384_train_400: 400 native 384x384 sub-tiles from 19 pure train_pool sides
2. ds_sub384_s20_inputs_only: GT-free 384x384 sub-tiles of unseen s20_front
3. q3_s1_train_600: 600 768x768 tiles from 19 pure train_pool sides (<=25 boxes/tile)
4. protocol.json frozen in artifacts
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256  # noqa: E402
from pcb_vlm.data.fics_dslr import FICS_RAW_TO_CANONICAL, parse_component_location, validate_box_within_image  # noqa: E402
from dslr_lib_r70 import TileSpec, compute_board_roi, generate_padded_tiles_768, render_tile_image  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R75_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213")
R75_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round75-20261213")

SEED = 75
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset(
    {"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"}
)

COMPACT_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] with integer coordinates in [0,1000], or [] if none.'
)


def load_fics_gt(tif_p: Path, csv_p: Path) -> List[Dict[str, Any]]:
    assert_not_sealed_path(tif_p)
    assert_not_sealed_path(csv_p)
    with Image.open(tif_p) as im:
        w, h = im.size
    anns: List[Dict[str, Any]] = []
    with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rt = (r.get("component_type") or "").strip()
            if rt not in FICS_RAW_TO_CANONICAL:
                continue
            _, bb, _ = parse_component_location(r.get("component_location") or "")
            validate_box_within_image(bb, w, h)
            anns.append({"ann_id": len(anns) + 1, "label": FICS_RAW_TO_CANONICAL[rt], "bbox": [float(v) for v in bb]})
    return anns


def box_tile_overlap_frac(bb: List[float], tile: TileSpec) -> float:
    x1, y1, x2, y2 = bb
    ix1 = max(x1, float(tile.roi_x1))
    iy1 = max(y1, float(tile.roi_y1))
    ix2 = min(x2, float(tile.roi_x2))
    iy2 = min(y2, float(tile.roi_y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    area = max(1e-6, (x2 - x1) * (y2 - y1))
    return ((ix2 - ix1) * (iy2 - iy1)) / area


def extract_tile_boxes(
    anns: List[Dict[str, Any]],
    tile: TileSpec,
    *,
    min_overlap_frac: float = 0.70,
    max_boxes: int = 25,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return (capped_boxes, any_gt_overlap). Strict empty requires any_gt_overlap == False."""
    any_overlap = False
    kept: List[Dict[str, Any]] = []
    ts = float(tile.tile_size)
    for a in anns:
        x1, y1, x2, y2 = a["bbox"]
        ix1 = max(x1, float(tile.roi_x1))
        iy1 = max(y1, float(tile.roi_y1))
        ix2 = min(x2, float(tile.roi_x2))
        iy2 = min(y2, float(tile.roi_y2))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        any_overlap = True
        frac = ((ix2 - ix1) * (iy2 - iy1)) / max(1e-6, (x2 - x1) * (y2 - y1))
        if frac < min_overlap_frac:
            continue
        nx1 = max(0, min(997, int(round(((ix1 - tile.roi_x1) / ts) * 1000.0))))
        ny1 = max(0, min(997, int(round(((iy1 - tile.roi_y1) / ts) * 1000.0))))
        nx2 = max(nx1 + 3, min(1000, int(round(((ix2 - tile.roi_x1) / ts) * 1000.0))))
        ny2 = max(ny1 + 3, min(1000, int(round(((iy2 - tile.roi_y1) / ts) * 1000.0))))
        if nx2 <= nx1 + 2 or ny2 <= ny1 + 2:
            continue
        kept.append({"bbox_2d": [nx1, ny1, nx2, ny2], "label": a["label"], "ann_id": a["ann_id"]})

    if len(kept) > max_boxes:
        rare_set = {"inductor", "diode", "transistor", "ic"}
        rare = [b for b in kept if b["label"] in rare_set]
        common = [b for b in kept if b["label"] not in rare_set]
        keep_n = max(0, max_boxes - len(rare))
        kept = rare[:max_boxes] + common[:keep_n]

    kept.sort(key=lambda b: (b["bbox_2d"][1], b["bbox_2d"][0], b["label"]))
    return kept, any_overlap


def select_stratified_round_robin(
    candidates: List[Dict[str, Any]],
    target_n: int,
    rng: random.Random,
    *,
    already_keys: Optional[set] = None,
) -> List[Dict[str, Any]]:
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    used = set(already_keys or set())
    for c in candidates:
        if c["key"] not in used:
            by_fam[c["family_id"]].append(c)
    for fam in by_fam:
        rng.shuffle(by_fam[fam])

    selected: List[Dict[str, Any]] = []
    fams = sorted(by_fam.keys())
    while len(selected) < target_n:
        progressed = False
        for fam in fams:
            if len(selected) >= target_n:
                break
            if by_fam[fam]:
                item = by_fam[fam].pop()
                if item["key"] not in used:
                    used.add(item["key"])
                    selected.append(item)
                    progressed = True
        if not progressed:
            break
    return selected


def build_train_corpus(
    side_records: List[Dict[str, Any]],
    *,
    tile_size: int,
    overlap: float,
    total_target: int,
    rare_cap: int,
    empty_target: int,
    out_img_dir: Path,
    rng: random.Random,
    include_ic_in_rare: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rare_classes = {"inductor", "diode", "transistor"} | ({"ic"} if include_ic_in_rare else set())
    rare_cands: List[Dict[str, Any]] = []
    nonempty_cands: List[Dict[str, Any]] = []
    empty_cands: List[Dict[str, Any]] = []
    tile_lookup: Dict[str, TileSpec] = {}
    side_info: Dict[str, Dict[str, Any]] = {}

    for rec in side_records:
        sid = rec["side_id"]
        tif_p = Path(rec["tif_path"])
        side_info[sid] = {"tif_path": tif_p, "board_id": rec["board_id"], "family_id": rec["family_id"]}
        tiles, stride = generate_padded_tiles_768(rec["roi_box"], tile_size=tile_size, overlap=overlap)
        for t in tiles:
            valid_frac = (t.valid_w * t.valid_h) / float(tile_size * tile_size)
            if valid_frac < 0.35:
                continue
            key = f"{sid}_t{t.tile_index:03d}"
            tile_lookup[key] = t
            boxes, any_ov = extract_tile_boxes(rec["anns"], t, min_overlap_frac=0.70, max_boxes=25)
            labels = [b["label"] for b in boxes]
            entry = {
                "key": key,
                "side_id": sid,
                "board_id": rec["board_id"],
                "family_id": rec["family_id"],
                "tile_index": t.tile_index,
                "tile_size": tile_size,
                "stride": stride,
                "boxes": [{"bbox_2d": b["bbox_2d"], "label": b["label"]} for b in boxes],
                "rare_score": sum(
                    4 if lb in ("inductor", "diode", "transistor") else (2 if lb == "ic" else 0)
                    for lb in labels
                ),
            }
            if boxes:
                nonempty_cands.append(entry)
                if any(lb in rare_classes for lb in labels):
                    rare_cands.append(entry)
            elif not any_ov and valid_frac >= 0.50:
                empty_cands.append(entry)

    # Sort rare candidates by higher rare_score (then balanced shuffle within score tiers)
    rng.shuffle(rare_cands)
    rare_cands.sort(key=lambda x: x["rare_score"], reverse=True)
    # Stratified pick up to rare_cap prioritizing inductor/diode/transistor first
    idt_cands = [c for c in rare_cands if any(b["label"] in ("inductor", "diode", "transistor") for b in c["boxes"])]
    other_rare = [c for c in rare_cands if c not in idt_cands]

    picked_rare = select_stratified_round_robin(idt_cands, rare_cap, rng)
    used_keys = {x["key"] for x in picked_rare}
    if len(picked_rare) < rare_cap:
        picked_rare.extend(select_stratified_round_robin(other_rare, rare_cap - len(picked_rare), rng, already_keys=used_keys))
        used_keys = {x["key"] for x in picked_rare}

    nonempty_target = total_target - empty_target
    picked_nonempty_rest = select_stratified_round_robin(
        nonempty_cands, nonempty_target - len(picked_rare), rng, already_keys=used_keys
    )
    used_keys.update(x["key"] for x in picked_nonempty_rest)
    picked_empty = select_stratified_round_robin(empty_cands, empty_target, rng, already_keys=used_keys)

    selected = picked_rare + picked_nonempty_rest + picked_empty
    rng.shuffle(selected)

    # Render only selected tiles grouped by side_id
    by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in selected:
        by_side[s["side_id"]].append(s)

    rows: List[Dict[str, Any]] = []
    class_counts: Counter = Counter()
    fam_counts: Counter = Counter()
    empty_count = 0

    for sid in sorted(by_side.keys()):
        with Image.open(side_info[sid]["tif_path"]) as im:
            board_rgb = im.convert("RGB")
            for item in by_side[sid]:
                t = tile_lookup[item["key"]]
                img = render_tile_image(board_rgb, t)
                img_path = out_img_dir / f"{item['key']}.png"
                img.save(img_path, format="PNG")
                target_str = json.dumps(item["boxes"], separators=(",", ":"))
                for b in item["boxes"]:
                    class_counts[b["label"]] += 1
                if not item["boxes"]:
                    empty_count += 1
                fam_counts[item["family_id"]] += 1
                rows.append(
                    {
                        "id": item["key"],
                        "board_id": item["board_id"],
                        "side_id": sid,
                        "family_id": item["family_id"],
                        "tile_index": item["tile_index"],
                        "tile_size": tile_size,
                        "image_path": str(img_path),
                        "prompt": COMPACT_PROMPT,
                        "target": target_str,
                        "box_count": len(item["boxes"]),
                        "is_empty": len(item["boxes"]) == 0,
                        "boxes": item["boxes"],
                    }
                )

    rows.sort(key=lambda r: r["id"])
    rng_order = random.Random(SEED + tile_size)
    rng_order.shuffle(rows)
    stats = {
        "total_tiles": len(rows),
        "nonempty_tiles": len(rows) - empty_count,
        "empty_tiles": empty_count,
        "pool_rare_candidates": len(rare_cands),
        "pool_nonempty_candidates": len(nonempty_cands),
        "pool_empty_candidates": len(empty_cands),
        "class_counts": dict(sorted(class_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
        "total_boxes": sum(class_counts.values()),
    }
    return rows, stats


def build_s20_sub384_inputs_only(s20_entry: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Build GT-free 384x384 sub-tiles for unseen s20_front."""
    assert s20_entry["side_id"] == "s20_front"
    tif_p = Path(s20_entry["tif_path"])
    assert_not_sealed_path(tif_p)
    roi_info = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)
    roi_box = roi_info["roi_box"]
    tiles, stride = generate_padded_tiles_768(roi_box, tile_size=384, overlap=0.20)

    out_tiles: List[Dict[str, Any]] = []
    with Image.open(tif_p) as im:
        board_rgb = im.convert("RGB")
        for t in tiles:
            tile_img = render_tile_image(board_rgb, t)
            png_p = out_dir / f"s20_front_sub384_t{t.tile_index:03d}.png"
            tile_img.save(png_p, format="PNG")
            out_tiles.append(
                {
                    "side_id": "s20_front",
                    "board_id": "s20",
                    "family_id": "FICS_UNIQ_S20",
                    "tile_index": t.tile_index,
                    "tile_size": 384,
                    "stride": stride,
                    "tile_spec": t.to_dict(),
                    "image_path": str(png_p),
                    "image_sha256": file_sha256(png_p),
                    "prompt": COMPACT_PROMPT,
                }
            )
    return {
        "schema_version": "r75_sub384_inputs_only_v1",
        "gt_included": False,
        "gt_read_during_build": False,
        "side_id": "s20_front",
        "roi_box": roi_box,
        "image_wh": [roi_info["image_w"], roi_info["image_h"]],
        "tile_size": 384,
        "overlap": 0.20,
        "stride": stride,
        "tile_count": len(out_tiles),
        "tiles": out_tiles,
    }


def main() -> None:
    rng = random.Random(SEED)
    R75_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus_dir = R75_CACHE / "corpus"
    ds_tr_dir = corpus_dir / "ds_sub384_tr"
    ds_s20_dir = corpus_dir / "ds_sub384_s20"
    q3_tr_dir = corpus_dir / "q3_s1_600"
    for d in (ds_tr_dir, ds_s20_dir, q3_tr_dir):
        d.mkdir(parents=True, exist_ok=True)

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    all_sides = idx_doc["local_non_sealed_fics_dslr_whole_boards"]
    train_entries = [e for e in all_sides if e.get("r68_role") == "train_pool"]
    s20_entries = [e for e in all_sides if e.get("side_id") == "s20_front"]
    assert len(train_entries) == 19, f"Expected 19 train sides, got {len(train_entries)}"
    assert len(s20_entries) == 1

    # Load pure train sides + GT
    train_records: List[Dict[str, Any]] = []
    train_families = set()
    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_IN_TRAIN, f"Forbidden board in train: {e['board_id']}"
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        roi_box = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        anns = load_fics_gt(tif_p, csv_p)
        train_families.add(e["family_id"])
        train_records.append(
            {
                "side_id": e["side_id"],
                "board_id": e["board_id"],
                "family_id": e["family_id"],
                "tif_path": str(tif_p),
                "roi_box": roi_box,
                "anns": anns,
            }
        )

    # 1. DeepSeek 400 sub384 train tiles
    ds_rows, ds_stats = build_train_corpus(
        train_records,
        tile_size=384,
        overlap=0.20,
        total_target=400,
        rare_cap=140,
        empty_target=60,
        out_img_dir=ds_tr_dir,
        rng=rng,
        include_ic_in_rare=True,
    )
    assert len(ds_rows) == 400, f"Expected 400 ds_sub384 rows, got {len(ds_rows)}"
    ds_train_json = corpus_dir / "ds_sub384_train_400.json"
    ds_train_json.write_text(json.dumps({"rows": ds_rows, "stats": ds_stats}, indent=2), encoding="utf-8")

    # 2. GT-free s20_front sub384 inputs ONLY (explicitly pass no csv_path!)
    s20_entry_gt_free = {
        "side_id": s20_entries[0]["side_id"],
        "board_id": s20_entries[0]["board_id"],
        "family_id": s20_entries[0]["family_id"],
        "tif_path": s20_entries[0]["tif_path"],
    }
    s20_sub384_doc = build_s20_sub384_inputs_only(s20_entry_gt_free, ds_s20_dir)
    s20_sub384_json = corpus_dir / "ds_sub384_s20_inputs_only.json"
    s20_sub384_json.write_text(json.dumps(s20_sub384_doc, indent=2), encoding="utf-8")

    # 3. Qwen3 600 Stage-1 768x768 train tiles
    q3_rows, q3_stats = build_train_corpus(
        train_records,
        tile_size=768,
        overlap=0.20,
        total_target=600,
        rare_cap=280,
        empty_target=60,
        out_img_dir=q3_tr_dir,
        rng=rng,
        include_ic_in_rare=True,
    )
    assert len(q3_rows) == 600, f"Expected 600 q3_s1 rows, got {len(q3_rows)}"
    q3_train_json = corpus_dir / "q3_s1_train_600.json"
    q3_train_json.write_text(json.dumps({"rows": q3_rows, "stats": q3_stats}, indent=2), encoding="utf-8")

    # 4. Freeze protocol.json
    protocol = {
        "round": "phase1_round75",
        "seed": SEED,
        "objective": "DeepSeek native sub384 Stage-1 + frozen ds_crop7_v2 AND Qwen3 600-tile Stage-1 + frozen qwen3_crop7_v2 on unseen s20_front",
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS),
        "train_pool_sides": len(train_records),
        "train_pool_families": sorted(train_families),
        "eval_side": "s20_front",
        "eval_family": "FICS_UNIQ_S20",
        "ds_sub384_train": {
            "path": str(ds_train_json),
            "sha256": file_sha256(ds_train_json),
            "stats": ds_stats,
        },
        "ds_sub384_s20_inputs": {
            "path": str(s20_sub384_json),
            "sha256": file_sha256(s20_sub384_json),
            "tile_count": s20_sub384_doc["tile_count"],
            "gt_included": False,
        },
        "q3_s1_train_600": {
            "path": str(q3_train_json),
            "sha256": file_sha256(q3_train_json),
            "stats": q3_stats,
        },
        "r74_frozen_adapters": {
            "ds_zoom256_box": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\ds_zoom256_box",
            "ds_crop7_v2": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\ds_crop7_v2",
            "qwen3_crop7_v2": r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\qwen3_crop7_v2",
        },
        "arms": [
            "deepseek_r75_sub384_s1",
            "deepseek_r75_sub384_2stage_pure",
            "qwen3_r75_s1_600",
            "qwen3_r75_s1_600_2stage_pure",
        ],
    }
    proto_p = R75_ARTIFACTS / "protocol.json"
    proto_p.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print("ds_sub384_train stats:", json.dumps(ds_stats))
    print("ds_sub384_s20 tile_count:", s20_sub384_doc["tile_count"])
    print("q3_s1_train_600 stats:", json.dumps(q3_stats))
    print("STEP1_R75_OK")


if __name__ == "__main__":
    main()
