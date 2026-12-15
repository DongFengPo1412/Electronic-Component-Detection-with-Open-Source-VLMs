"""Round 91 Step 2: Build Qwen2 Crop7-v6 Real Hard-Mined Corpus (1,440 crops, 448px ctx=1.8 box_width=3),
GT-free 2,200-view Rot4 input manifest (550 orig from R81 + 1,650 rot3 from R85),
and freeze R91 protocol.json before training/evaluation.
Zero sealed/eval boards allowed (board_id not in FORBIDDEN_IN_TRAIN, assert_not_sealed_board).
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
R81_Q2_550_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")
R85_Q2_ROT3_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round85-20261213\inputs\r85_q2_550_rot3_inputs_only.json")

R91_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213")
R91_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round91-20261213")
MINED_JSON = R91_CACHE / "corpus" / "r91_q2_mined_stage1_hard_examples.json"
SEED = 91


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("corpus/q2_crop7v6_train", "adapters", "raw", "inputs"):
        (R91_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R91_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    mined_doc = json.loads(MINED_JSON.read_text(encoding="utf-8"))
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
        for sb in sample_shifted_hard_bg_r76(gt_bbs, roi_box, 14, rng, iou_min=0.05, iou_max=0.35):
            shift_bg_pool.append({
                "side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"],
                "family_id": e["family_id"], "label": "background", "bbox": sb, "source": "shift_bg",
            })

    mined_pure_pool = []
    for x in mined_doc["pure_bg"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(x["board_id"])
        mined_pure_pool.append({
            "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": "s1_mined_pure_bg",
        })

    mined_low_pool = []
    for x in mined_doc["low_iou_bg"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(x["board_id"])
        mined_low_pool.append({
            "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": "s1_mined_low_iou_bg",
        })

    mined_conf_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for x in mined_doc["wrong_cls_pos"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(x["board_id"])
        mined_conf_by_cls[x["label"]].append({
            "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": x["label"], "bbox": x["gt_bbox_px"], "source": "s1_mined_wrong_cls",
        })

    augs_6 = ("orig", "rot90", "rot180", "rot270", "hflip", "vflip")
    selected: List[Dict[str, Any]] = []

    # 360 Backgrounds: prioritize real Qwen2 Stage-1 FPs up to 280 (50% pure_bg / 50% low_iou_bg target, max 4x oversampling)
    max_pure = len(mined_pure_pool) * 4
    max_low = len(mined_low_pool) * 4
    q_real_bg = min(280, max_pure + max_low)
    assert q_real_bg >= 10, f"Too few mined backgrounds ({q_real_bg})"
    target_half = q_real_bg // 2
    q_p = min(max_pure, target_half)
    q_l = min(max_low, q_real_bg - q_p)
    if q_p + q_l < q_real_bg:
        q_p = min(max_pure, q_real_bg - q_l)
    if q_p > 0:
        selected.extend(select_stratified_with_augs(mined_pure_pool, q_p, rng, augs=augs_6))
    if q_l > 0:
        selected.extend(select_stratified_with_augs(mined_low_pool, q_l, rng, augs=augs_6))

    actual_real_bg = sum(1 for s in selected if s["source"].startswith("s1_mined"))
    rem_bg = 360 - actual_real_bg
    q_shift = int(round(rem_bg * 0.75))
    q_rand = rem_bg - q_shift
    selected.extend(select_stratified_with_augs(shift_bg_pool, q_shift, rng, augs=augs_6))
    selected.extend(select_stratified_with_augs(rand_bg_pool, q_rand, rng, augs=augs_6))

    # 1,080 Balanced Positives matching R88 quotas
    pos_quotas = {"capacitor": 165, "resistor": 165, "ic": 165, "diode": 195, "inductor": 185, "transistor": 205}
    for cls, q in pos_quotas.items():
        cpool = mined_conf_by_cls[cls]
        q_conf = min(q // 3, len(cpool) * 3) if cpool else 0
        if q_conf > 0:
            selected.extend(select_stratified_with_augs(cpool, q_conf, rng, augs=augs_6))
        rem_q = q - q_conf
        max_pool_cap = len(by_class_pool[cls]) * len(augs_6)
        while rem_q > 0:
            take = min(rem_q, max_pool_cap)
            selected.extend(select_stratified_with_augs(by_class_pool[cls], take, rng, augs=augs_6))
            rem_q -= take

    assert len(selected) == 1440, f"Expected 1440 crops, got {len(selected)}"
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
                if it["label"] != "background" and (idx % 2 == 1):
                    bb, _ = jitter_bbox_realistic(bb, iw, ih, rng)
                bf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                cf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                out_p = R91_CACHE / "corpus" / "q2_crop7v6_train" / f"tr91_{idx:04d}_{it['board_id']}_{it['label']}_{it['aug']}.png"
                if not out_p.is_file():
                    render_redbox_crop_v5(
                        rgb, bb, out_size=448, context_scale=1.8, min_side=96.0, box_expand=0.0,
                        aug=it["aug"], box_width=3, bright_factor=bf, contrast_factor=cf,
                    ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr91_{idx:04d}",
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

    corpus_p = R91_CACHE / "corpus" / "q2_crop7_v6_hardmine_1440.json"
    stats = {
        "total": len(crop_records),
        "class_counts": dict(sorted(class_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "render_params": {"out_size": 448, "context_scale": 1.8, "min_side": 96.0, "box_expand": 0.0, "box_width": 3},
    }
    corpus_p.write_text(json.dumps({"schema_version": "r91_q2_crop7v6_1440_v1", "seed": SEED, "stats": stats, "crops": crop_records}, indent=2), encoding="utf-8")

    # Build GT-free 2,200-view Rot4 input manifest (550 orig from R81 + 1,650 rot3 from R85)
    d81 = json.loads(R81_Q2_550_IN.read_text(encoding="utf-8"))
    d85 = json.loads(R85_Q2_ROT3_IN.read_text(encoding="utf-8"))
    assert d81.get("gt_included") is False and d85.get("gt_included") is False
    assert len(d81["proposals"]) == 550 and len(d85["views"]) == 1650

    rot4_views: List[Dict[str, Any]] = []
    for p in d81["proposals"]:
        assert_not_sealed_board(p["board_id"])
        ip = Path(p["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == p["image_sha256"]
        rot4_views.append({
            "view_id": f"{p['crop_id']}__orig",
            "crop_id": p["crop_id"],
            "view": "orig",
            "side_id": p["side_id"],
            "board_id": p["board_id"],
            "orig_label": p["orig_label"],
            "bbox": p["bbox"],
            "image_path": str(ip),
            "image_sha256": p["image_sha256"],
        })
    for v in d85["views"]:
        assert_not_sealed_board(v["board_id"])
        ip = Path(v["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == v["image_sha256"]
        rot4_views.append({
            "view_id": v["view_id"],
            "crop_id": v["crop_id"],
            "view": v["view"],
            "side_id": v["side_id"],
            "board_id": v["board_id"],
            "orig_label": v["orig_label"],
            "bbox": v["bbox"],
            "image_path": str(ip),
            "image_sha256": v["image_sha256"],
        })
    assert len(rot4_views) == 2200

    rot4_in_p = R91_CACHE / "inputs" / "r91_q2_550_rot4_inputs_only.json"
    rot4_in_p.write_text(
        json.dumps({
            "schema_version": "r91_q2_550_rot4_inputs_v1",
            "gt_included": False,
            "proposals_count": 550,
            "views_count": len(rot4_views),
            "views": rot4_views,
        }, indent=2),
        encoding="utf-8",
    )

    r81_meta = json.loads(R81_META.read_text(encoding="utf-8"))
    mine_meta = json.loads((R91_CACHE / "raw" / "r91_q2_train_s1_mine_meta.json").read_text(encoding="utf-8"))
    protocol = {
        "schema_version": "r91_protocol_v1",
        "round": "phase1_round91",
        "status": "PRE_REGISTERED",
        "goal": (
            "Test whether R88/R90 Real Stage-1 Hard-Mined Stage-2 Adaptation (Crop7-v6) transfers symmetrically "
            "to Qwen2-VL-2B-Instruct over frozen 550 Stage-1 proposals (2,200 Rot4 views, DSLR_DEV_6FAM 583 GT)."
        ),
        "model": {
            "id": "Qwen/Qwen2-VL-2B-Instruct",
            "transformers_version_required": "4.46.x_no_overlay",
            "warmstart_from": "R81 qwen2_r81_crop7v4",
            "warmstart_lora_sha256": r81_meta["lora_sha256"],
            "warmstart_merger_sha256": r81_meta["merger_sha256"],
            "min_max_pixels": 102400,
        },
        "hard_mine_stats": mine_meta["counts"],
        "corpus": {"path": str(corpus_p), "sha256": file_sha256(corpus_p), "stats": stats},
        "eval_inputs": {"path": str(rot4_in_p), "sha256": file_sha256(rot4_in_p), "views": 2200, "proposals": 550},
        "hypotheses": {
            "H1_transfer": (
                "qwen2_r91_v6_rot4 improves DSLR_DEV_6FAM Micro-F1 over R85 qwen2_r85_rot4_tta (0.4117) by >= +0.020, "
                "cuts pure_background_lt01 + low_iou_01_to_05 FPs by >= 25%, and reduces ECE from 0.3233 to < 0.20."
            ),
            "H2_diagnostic_alt": (
                "If Micro-F1 gain < +0.020 despite FP suppression, quantify Precision/Recall tradeoff vs 0.5832 Oracle ceiling "
                "to isolate whether Stage-2 cannot fix low_iou (0.10-0.50) proposals without Stage-1 localization uplift."
            ),
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R91_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R91_Q2_CROP7V6_OK crops={len(crop_records)} views={len(rot4_views)} sources={stats['source_counts']}")


if __name__ == "__main__":
    main()
