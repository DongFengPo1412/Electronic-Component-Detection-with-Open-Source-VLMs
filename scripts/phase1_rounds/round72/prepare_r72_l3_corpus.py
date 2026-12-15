"""Prepare DeepSeek Level-3 Single-Box Flip-Shift train/test corpus & freeze R72 protocol.json."""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path
from dual_scorers_r68 import file_sha256
from pcb_vlm.data.fics_dslr import FICS_RAW_TO_CANONICAL, parse_component_location, validate_box_within_image
from dslr_lib_r70 import OVERLAP_DEFAULT, PAD_RGB, TILE_SIZE_DEFAULT, TileSpec, compute_board_roi, generate_padded_tiles_768, render_tile_image

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R71_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round71-20261213")
R72_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round72-20261213")
R72_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round72-20261213")

SEED = 72
PRIORITY = ("ic", "diode", "inductor", "transistor", "capacitor", "resistor")
DEV_CANDIDATES = ("s20_front", "s1_front", "s2_front", "s3_front", "s4_front")
FORBIDDEN_EXTRA = FORBIDDEN_SEALED_BOARDS | frozenset({"s31", "s31_front"})

L3_PROMPT_TPL = (
    "Locate the {cls} in this PCB image. Output ONLY valid JSON: "
    '{{"bbox_2d":[x1,y1,x2,y2]}} with integer coordinates in [0,1000], or null if absent.'
)
COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    'Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: '
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] '
    "with integer coordinates in [0,1000], or [] if none."
)


def load_gt(tif_p: Path, csv_p: Path) -> List[Dict[str, Any]]:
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
            anns.append({"label": FICS_RAW_TO_CANONICAL[rt], "bbox": [float(v) for v in bb]})
    return anns


def find_single_instance_tiles(
    entries: List[Dict[str, Any]],
    max_tiles: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Find tiles where target_class has EXACTLY ONE intersecting GT box fully inside tile."""
    cands: List[Dict[str, Any]] = []
    for e in sorted(entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        roi = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        t_specs, _ = generate_padded_tiles_768(roi, tile_size=TILE_SIZE_DEFAULT, overlap=OVERLAP_DEFAULT)
        anns = load_gt(tif_p, csv_p)
        for ts in t_specs:
            tx1, ty1, tx2, ty2 = float(ts.roi_x1), float(ts.roi_y1), float(ts.roi_x2), float(ts.roi_y2)
            by_cls_inter: Dict[str, List[List[float]]] = {}
            by_cls_full: Dict[str, List[List[int]]] = {}
            for a in anns:
                bx1, by1, bx2, by2 = a["bbox"]
                if min(bx2, tx2) <= max(bx1, tx1) or min(by2, ty2) <= max(by1, ty1):
                    continue
                cls = a["label"]
                by_cls_inter.setdefault(cls, []).append(a["bbox"])
                if bx1 >= tx1 and by1 >= ty1 and bx2 <= tx2 and by2 <= ty2:
                    nx1 = max(0, min(1000, int(round(((bx1 - tx1) / ts.tile_size) * 1000.0))))
                    ny1 = max(0, min(1000, int(round(((by1 - ty1) / ts.tile_size) * 1000.0))))
                    nx2 = max(0, min(1000, int(round(((bx2 - tx1) / ts.tile_size) * 1000.0))))
                    ny2 = max(0, min(1000, int(round(((by2 - ty1) / ts.tile_size) * 1000.0))))
                    if nx2 > nx1 and ny2 > ny1:
                        by_cls_full.setdefault(cls, []).append([nx1, ny1, nx2, ny2])
            for prio, cls in enumerate(PRIORITY):
                if len(by_cls_inter.get(cls, [])) == 1 and len(by_cls_full.get(cls, [])) == 1:
                    cands.append({
                        "prio": prio,
                        "tile_uid": f"{sid}_T{ts.tile_index:03d}",
                        "side_id": sid,
                        "board_id": e["board_id"],
                        "family_id": e["family_id"],
                        "tif_path": str(tif_p),
                        "tile_spec": ts,
                        "target_class": cls,
                        "orig_norm_box": by_cls_full[cls][0],
                    })
                    break
    rng.shuffle(cands)
    cands.sort(key=lambda x: x["prio"])
    # Deduplicate tile_uid and balance across classes if abundant
    picked: List[Dict[str, Any]] = []
    used_uids = set()
    for c in cands:
        if c["tile_uid"] in used_uids:
            continue
        used_uids.add(c["tile_uid"])
        picked.append(c)
        if len(picked) >= max_tiles:
            break
    return picked


def hflip_box(b: List[int]) -> List[int]:
    return [1000 - b[2], b[1], 1000 - b[0], b[3]]


def vflip_box(b: List[int]) -> List[int]:
    return [b[0], 1000 - b[3], b[2], 1000 - b[1]]


def materialize_l3_records(
    selected: List[Dict[str, Any]],
    out_dir: Path,
    prefix: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_side: Dict[str, List[Dict[str, Any]]] = {}
    for s in selected:
        by_side.setdefault(s["side_id"], []).append(s)

    samples: List[Dict[str, Any]] = []
    sealed_gt: Dict[str, Any] = {}
    pair_idx = 0
    for sid, items in sorted(by_side.items()):
        with Image.open(items[0]["tif_path"]) as im:
            rgb = im.convert("RGB")
            for item in items:
                pair_idx += 1
                pid = f"{prefix}_P{pair_idx:02d}_{item['tile_uid']}_{item['target_class']}"
                base_img = render_tile_image(rgb, item["tile_spec"], pad_rgb=PAD_RGB)
                orig_p = out_dir / f"{pid}__orig.png"
                hf_p = out_dir / f"{pid}__hflip.png"
                vf_p = out_dir / f"{pid}__vflip.png"
                base_img.save(orig_p)
                base_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(hf_p)
                base_img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(vf_p)

                ob = item["orig_norm_box"]
                for var, vp, bb in (
                    ("orig", orig_p, ob),
                    ("hflip", hf_p, hflip_box(ob)),
                    ("vflip", vf_p, vflip_box(ob)),
                ):
                    qid = f"{pid}__{var}"
                    samples.append({
                        "query_id": qid,
                        "pair_id": pid,
                        "variant": var,
                        "target_class": item["target_class"],
                        "is_blank_control": False,
                        "image_path": str(vp),
                        "image_sha256": file_sha256(vp),
                        "prompt": L3_PROMPT_TPL.format(cls=item["target_class"]),
                    })
                    sealed_gt[qid] = {
                        "pair_id": pid,
                        "variant": var,
                        "target_class": item["target_class"],
                        "is_blank_control": False,
                        "bbox_norm1000": bb,
                        "target_text": json.dumps({"bbox_2d": bb}, separators=(",", ":")),
                    }
    return samples, sealed_gt


def main() -> None:
    rng = random.Random(SEED)
    R72_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus_dir = R72_CACHE / "corpus"
    l3_tiles_dir = corpus_dir / "l3_tiles"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    l3_tiles_dir.mkdir(parents=True, exist_ok=True)

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    by_side = {e["side_id"]: e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"]}
    train_entries = [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e["r68_role"] == "train_pool"]
    dev_entries = [by_side[s] for s in DEV_CANDIDATES]

    for e in train_entries + dev_entries:
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_EXTRA

    train_picked = find_single_instance_tiles(train_entries, max_tiles=60, rng=rng)
    test_picked = find_single_instance_tiles(dev_entries, max_tiles=8, rng=rng)
    assert len(train_picked) >= 20, f"Too few train L3 tiles: {len(train_picked)}"
    assert len(test_picked) == 8, f"Expected 8 test L3 tiles, got {len(test_picked)}"

    tr_samples, tr_gt = materialize_l3_records(train_picked, l3_tiles_dir / "train", "L3_TR")
    te_samples, te_gt = materialize_l3_records(test_picked, l3_tiles_dir / "test", "L3_TE")

    blank_p = l3_tiles_dir / "blank_gray_768.png"
    Image.new("RGB", (TILE_SIZE_DEFAULT, TILE_SIZE_DEFAULT), PAD_RGB).save(blank_p)
    blank_sha = file_sha256(blank_p)

    blank_classes = ("ic", "resistor", "capacitor", "diode")
    for cls in blank_classes:
        for k in range(6):
            qid = f"L3_TR__{cls}__blank_{k+1}"
            tr_samples.append({
                "query_id": qid, "pair_id": f"L3_TR_BLANK_{cls}", "variant": "blank",
                "target_class": cls, "is_blank_control": True,
                "image_path": str(blank_p), "image_sha256": blank_sha,
                "prompt": L3_PROMPT_TPL.format(cls=cls),
            })
            tr_gt[qid] = {"pair_id": f"L3_TR_BLANK_{cls}", "variant": "blank", "target_class": cls, "is_blank_control": True, "bbox_norm1000": None, "target_text": "null"}

        qid_t = f"L3_TE__{cls}__blank"
        te_samples.append({
            "query_id": qid_t, "pair_id": f"L3_TE_BLANK_{cls}", "variant": "blank",
            "target_class": cls, "is_blank_control": True,
            "image_path": str(blank_p), "image_sha256": blank_sha,
            "prompt": L3_PROMPT_TPL.format(cls=cls),
        })
        te_gt[qid_t] = {"pair_id": f"L3_TE_BLANK_{cls}", "variant": "blank", "target_class": cls, "is_blank_control": True, "bbox_norm1000": None, "target_text": "null"}

    # Merge target_text cleanly ONLY into train file; test file remains strictly GT-free!
    train_final = [{**s, "target_text": tr_gt[s["query_id"]]["target_text"]} for s in tr_samples]
    tr_path = corpus_dir / "ds_l3_single_box_train.json"
    tr_path.write_text(json.dumps({"schema_version": "r72_ds_l3_train_v1", "seed": SEED, "samples": train_final}, indent=2), encoding="utf-8")

    te_in_path = corpus_dir / "ds_l3_test_inputs_only.json"
    te_in_path.write_text(json.dumps({"schema_version": "r72_ds_l3_test_inputs_v1", "gt_included": False, "samples": te_samples}, indent=2), encoding="utf-8")

    te_gt_path = corpus_dir / "sealed_l3_test_gt.json"
    te_gt_path.write_text(json.dumps({"schema_version": "r72_ds_l3_test_gt_v1", "gt_by_query": te_gt}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r72_protocol_v1",
        "round": "phase1_round72",
        "track": "DeepSeek_L3_And_Fair_3Model_TableB_240Tile_Benchmark",
        "shared_tableB_corpus": str(R71_CACHE / "train_corpus" / "tableB_train_sft_240.json"),
        "shared_tableB_budget": {"tiles": 240, "epochs": 2, "grad_accum": 8, "optimizer_steps": 60, "lora_r": 16, "lora_alpha": 32, "visual_tokens": 576, "seed": 71},
        "eval_target": {"board": "s20_front", "gt_count": 111, "tiles": 35, "inputs_only": str(R70_CACHE / "r70_inputs_only.json")},
        "prompts": {"l3_template": L3_PROMPT_TPL, "compact_t768_prompt": COMPACT_T768_PROMPT},
        "sealed_holdout_protection": {"forbidden_boards": sorted(FORBIDDEN_EXTRA), "sealed_opened": False},
        "artifacts": {
            "ds_l3_train": str(tr_path),
            "ds_l3_test_inputs_only": str(te_in_path),
            "ds_l3_test_gt_sealed": str(te_gt_path),
        },
    }
    (R72_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"STEP1_R72_OK l3_train={len(train_final)} (src={len(train_picked)}) l3_test={len(te_samples)} "
        f"tr_cls={dict(Counter(x['target_class'] for x in train_picked))} te_cls={dict(Counter(x['target_class'] for x in test_picked))}"
    )


if __name__ == "__main__":
    main()
