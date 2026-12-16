"""Round 96 Step 2b: Build Qwen2 Multi-Scale Hard-Mined Crop7-v7 Corpus (1,680 crops: 480 BG + 1,200 FG,
combining real R96 Sub-448 Stage-1 errors and R91 T768 Stage-1 errors with 19 pure-train DSLR boards),
verify all 4,612 cached Rot4 eval views (2,200 T768 + 2,412 Sub-448), and freeze R96 protocol.json (zero GT read).
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, R76_SCRIPTS, R80_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256  # noqa: E402
from dslr_lib_r70 import compute_board_roi  # noqa: E402
from prepare_r74_corpora import load_fics_gt, sample_random_bg  # noqa: E402
from prepare_r76_corpora import sample_shifted_hard_bg_r76, select_stratified_with_augs  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN, jitter_bbox_realistic  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT, render_redbox_crop_v5  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R81_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
R91_MINED = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\corpus\r91_q2_mined_stage1_hard_examples.json")
R91_T768_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\inputs\r91_q2_550_rot4_inputs_only.json")
R93_SUB_S20_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\inputs\r93_q2_s20_sub448_s2_rot4_inputs_only.json")
R94_SUB_3B_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213\inputs\r94_q2_3boards_sub448_s2_rot4_inputs_only.json")
R95_SUB_2B_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round95-20261213\inputs\r95_q2_2boards_sub448_s2_rot4_inputs_only.json")

R96_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213")
R96_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round96-20261213")
R96_MINED = R96_CACHE / "corpus" / "r96_q2_mined_sub448_hard_examples.json"
SEED = 96


def _pick_mined_bg(low_pool: List[Dict[str, Any]], pure_pool: List[Dict[str, Any]], quota: int, augs: tuple, rng: random.Random) -> List[Dict[str, Any]]:
    cap_l = len(low_pool) * 4
    cap_p = len(pure_pool) * 4
    usable = min(quota, cap_l + cap_p)
    if usable == 0:
        return []
    target_l = min(cap_l, int(round(usable * 0.60)))
    target_p = min(cap_p, usable - target_l)
    if target_l + target_p < usable:
        target_l = min(cap_l, usable - target_p)
    picked: List[Dict[str, Any]] = []
    if target_l > 0:
        picked.extend(select_stratified_with_augs(low_pool, target_l, rng, augs=augs))
    if target_p > 0:
        picked.extend(select_stratified_with_augs(pure_pool, target_p, rng, augs=augs))
    return picked


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("corpus/q2_crop7v7_train", "adapters", "raw", "inputs"):
        (R96_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R96_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    mined_r91 = json.loads(R91_MINED.read_text(encoding="utf-8"))
    mined_r96 = json.loads(R96_MINED.read_text(encoding="utf-8"))

    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    train_entries = [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e.get("r68_role") == "train_pool"]
    assert len(train_entries) == 19

    by_class_pool: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    rand_bg_pool: List[Dict[str, Any]] = []
    shift_bg_pool: List[Dict[str, Any]] = []

    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_IN_TRAIN
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        assert_not_sealed_path(tif_p)
        roi_box = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        anns = load_fics_gt(tif_p, csv_p)
        gt_bbs = [a["bbox"] for a in anns]
        for a in anns:
            by_class_pool[a["label"]].append({
                "side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"],
                "family_id": e["family_id"], "label": a["label"], "bbox": a["bbox"], "source": "train_gt",
            })
        for nb in sample_random_bg(roi_box, gt_bbs, 8, rng):
            rand_bg_pool.append({
                "side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"],
                "family_id": e["family_id"], "label": "background", "bbox": nb, "source": "rand_bg",
            })
        for sb in sample_shifted_hard_bg_r76(gt_bbs, roi_box, 16, rng, iou_min=0.08, iou_max=0.42):
            shift_bg_pool.append({
                "side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"],
                "family_id": e["family_id"], "label": "background", "bbox": sb, "source": "shift_bg",
            })

    def _convert_mined_bg(items: List[Dict[str, Any]], src_tag: str) -> List[Dict[str, Any]]:
        out = []
        for x in items:
            assert x["board_id"] not in FORBIDDEN_IN_TRAIN
            assert_not_sealed_board(x["board_id"])
            assert_not_sealed_path(Path(x["image_path"]))
            out.append({
                "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
                "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": src_tag,
            })
        return out

    sub_pure = _convert_mined_bg(mined_r96["pure_bg"], "s1_sub448_pure_bg")
    sub_low = _convert_mined_bg(mined_r96["low_iou_bg"], "s1_sub448_low_iou_bg")
    t768_pure = _convert_mined_bg(mined_r91["pure_bg"], "s1_t768_pure_bg")
    t768_low = _convert_mined_bg(mined_r91["low_iou_bg"], "s1_t768_low_iou_bg")

    mined_conf_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for items, src_tag in ((mined_r96["wrong_cls_pos"], "s1_sub448_wrong_cls"), (mined_r91["wrong_cls_pos"], "s1_t768_wrong_cls")):
        for x in items:
            assert x["board_id"] not in FORBIDDEN_IN_TRAIN
            assert_not_sealed_board(x["board_id"])
            assert_not_sealed_path(Path(x["image_path"]))
            if x["label"] not in CANONICAL_SIX:
                continue
            mined_conf_by_cls[x["label"]].append({
                "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
                "family_id": x["family_id"], "label": x["label"], "bbox": x.get("bbox_px", x["gt_bbox_px"]),
                "source": src_tag,
            })

    augs_6 = ("orig", "rot90", "rot180", "rot270", "hflip", "vflip")
    selected: List[Dict[str, Any]] = []

    # 480 Backgrounds: up to 360 real mined BG (target 200 Sub-448 + 160 T768; top up from the other if needed)
    sel_sub_bg = _pick_mined_bg(sub_low, sub_pure, 200, augs_6, rng)
    sel_t768_bg = _pick_mined_bg(t768_low, t768_pure, 360 - len(sel_sub_bg), augs_6, rng)
    selected.extend(sel_sub_bg)
    selected.extend(sel_t768_bg)
    rem_bg = 480 - (len(sel_sub_bg) + len(sel_t768_bg))
    q_shift = int(round(rem_bg * 0.75))
    q_rand = rem_bg - q_shift
    selected.extend(select_stratified_with_augs(shift_bg_pool, q_shift, rng, augs=augs_6))
    selected.extend(select_stratified_with_augs(rand_bg_pool, q_rand, rng, augs=augs_6))

    # 1,200 Foregrounds: 200 per class across CANONICAL_SIX
    for cls in CANONICAL_SIX:
        cpool = mined_conf_by_cls[cls]
        q_conf = min(80, len(cpool) * 3) if cpool else 0
        if q_conf > 0:
            selected.extend(select_stratified_with_augs(cpool, q_conf, rng, augs=augs_6))
        rem_q = 200 - q_conf
        max_pool_cap = len(by_class_pool[cls]) * len(augs_6)
        while rem_q > 0:
            take = min(rem_q, max_pool_cap)
            selected.extend(select_stratified_with_augs(by_class_pool[cls], take, rng, augs=augs_6))
            rem_q -= take

    assert len(selected) == 1680, f"Expected 1680 crops, got {len(selected)}"
    rng.shuffle(selected)

    by_img: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, it in enumerate(selected):
        by_img[it["img_path"]].append((idx, it))

    crop_records: List[Dict[str, Any]] = [None] * len(selected)  # type: ignore[list-item]
    class_counts: Counter = Counter()
    source_counts: Counter = Counter()

    for img_p_str, pairs in sorted(by_img.items()):
        with Image.open(img_p_str) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            for idx, it in pairs:
                bb = it["bbox"]
                if it["source"] == "train_gt" and (idx % 2 == 1):
                    bb, _ = jitter_bbox_realistic(bb, iw, ih, rng)
                bf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                cf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                out_p = R96_CACHE / "corpus" / "q2_crop7v7_train" / f"tr96_{idx:04d}_{it['board_id']}_{it['label']}_{it['aug']}.png"
                if not out_p.is_file():
                    render_redbox_crop_v5(
                        rgb, bb, out_size=448, context_scale=1.8, min_side=96.0, box_expand=0.0,
                        aug=it["aug"], box_width=3, bright_factor=bf, contrast_factor=cf,
                    ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr96_{idx:04d}",
                    "side_id": it["side_id"],
                    "board_id": it["board_id"],
                    "family_id": it["family_id"],
                    "label": it["label"],
                    "source": it["source"],
                    "aug": it["aug"],
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_V4_PROMPT,
                    "target_label": it["label"],
                }
                class_counts[it["label"]] += 1
                source_counts[it["source"]] += 1

    corpus_p = R96_CACHE / "corpus" / "q2_crop7_v7_multiscale_1680.json"
    stats = {
        "total": len(crop_records),
        "class_counts": dict(sorted(class_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "render_params": {"out_size": 448, "context_scale": 1.8, "min_side": 96.0, "box_expand": 0.0, "box_width": 3},
    }
    corpus_p.write_text(json.dumps({"schema_version": "r96_q2_crop7v7_1680_v1", "seed": SEED, "stats": stats, "crops": crop_records}, indent=2), encoding="utf-8")

    # Verify & assemble GT-free eval manifests (2,200 T768 + 2,412 Sub-448 = 4,612 views)
    def _verify_views(paths: List[Path]) -> List[Dict[str, Any]]:
        views: List[Dict[str, Any]] = []
        for p in paths:
            d = json.loads(p.read_text(encoding="utf-8"))
            assert d.get("gt_included") is False
            for v in d["views"]:
                assert_not_sealed_board(v["board_id"])
                ip = Path(v["image_path"])
                assert_not_sealed_path(ip)
                assert file_sha256(ip) == v["image_sha256"], f"SHA mismatch on view {v['view_id']}"
                views.append({
                    "view_id": v["view_id"], "crop_id": v["crop_id"], "view": v["view"],
                    "side_id": v["side_id"], "board_id": v["board_id"],
                    "orig_label": v["orig_label"], "bbox": v["bbox"],
                    "image_path": str(ip), "image_sha256": v["image_sha256"],
                })
        return views

    t768_views = _verify_views([R91_T768_ROT4_IN])
    sub448_views = _verify_views([R93_SUB_S20_IN, R94_SUB_3B_IN, R95_SUB_2B_IN])
    assert len(t768_views) == 2200 and len(sub448_views) == 2412

    t768_out_p = R96_CACHE / "inputs" / "r96_q2_t768_2200_rot4_inputs_only.json"
    sub448_out_p = R96_CACHE / "inputs" / "r96_q2_sub448_2412_rot4_inputs_only.json"
    t768_out_p.write_text(json.dumps({"schema_version": "r96_t768_2200_v1", "gt_included": False, "views_count": 2200, "views": t768_views}, indent=2), encoding="utf-8")
    sub448_out_p.write_text(json.dumps({"schema_version": "r96_sub448_2412_v1", "gt_included": False, "views_count": 2412, "views": sub448_views}, indent=2), encoding="utf-8")

    r81_meta = json.loads(R81_META.read_text(encoding="utf-8"))
    mine_meta = json.loads((R96_CACHE / "raw" / "r96_q2_sub448_mine_meta.json").read_text(encoding="utf-8"))
    protocol = {
        "schema_version": "r96_protocol_v1",
        "round": "phase1_round96",
        "status": "PRE_REGISTERED",
        "goal": (
            "Test whether Qwen2-VL-2B Multi-Scale Real Stage-1 Hard-Mined Stage-2 (Crop7-v7, mining both Sub-448 and T768 "
            "real Stage-1 errors; warm-started cleanly from R81 Crop7-v4) closes the gap toward its 0.8234 Oracle ceiling "
            "across DSLR_DEV_6FAM (583 GT, 4,612 Rot4 views)."
        ),
        "model": {
            "id": "Qwen/Qwen2-VL-2B-Instruct",
            "transformers_version_required": "4.46.x_no_overlay",
            "warmstart_from": "R81 qwen2_r81_crop7v4",
            "warmstart_lora_sha256": r81_meta["lora_sha256"],
            "warmstart_merger_sha256": r81_meta["merger_sha256"],
            "min_max_pixels": 102400,
        },
        "sub448_hard_mine_stats": mine_meta["counts"],
        "corpus": {"path": str(corpus_p), "sha256": file_sha256(corpus_p), "stats": stats},
        "eval_inputs": {
            "t768_path": str(t768_out_p), "t768_sha256": file_sha256(t768_out_p), "t768_views": 2200,
            "sub448_path": str(sub448_out_p), "sub448_sha256": file_sha256(sub448_out_p), "sub448_views": 2412,
        },
        "hypotheses": {
            "H1_multiscale_hardmine": (
                "qwen2_r96_union_v7_rot4 improves 6-family DSLR_DEV_6FAM Micro-F1 and Macro-F1 over R95 qwen2_r95_union_v6_rot4 "
                "(0.5433 / 0.3948) and R95 union_v4 (0.5278) by suppressing Sub-448 low_iou_bg & pure_bg FPs while protecting recall."
            ),
            "H2_ensemble_and_calibration": (
                "Blending Crop7-v6 + Crop7-v7 (8-view) or v4+v6+v7 (12-view) achieves new all-time Qwen2 Micro-F1, Macro-F1, "
                "AP50, and calibrated 10-bin ECE across 583 GT & 5-fresh 472 GT."
            ),
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R96_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R96_Q2_CROP7V7_OK crops=1680 t768_views=2200 sub448_views=2412 sources={stats['source_counts']}")


if __name__ == "__main__":
    main()
