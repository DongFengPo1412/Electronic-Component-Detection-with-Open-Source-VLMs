"""Round 88 Track B Part 2: Build Crop7-v6 Real Hard-Mined Corpus (1,440 crops, 448px ctx=1.8 box_width=3)
and freeze R88 artifacts/protocol.json before training/evaluation.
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

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256  # noqa: E402
from dslr_lib_r70 import compute_board_roi  # noqa: E402
from prepare_r74_corpora import load_fics_gt, sample_random_bg  # noqa: E402
from prepare_r76_corpora import sample_shifted_hard_bg_r76, select_stratified_with_augs  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN, jitter_bbox_realistic  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT, render_redbox_crop_v5  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R80_S101_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_train_meta.json")
R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R81_Q2_550_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\inputs\r81_q2_6board_550_ctx18_inputs_only.json")

R88_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213")
R88_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round88-20261213")
MINED_JSON = R88_CACHE / "corpus" / "r88_mined_stage1_hard_examples.json"
SEED = 88


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("corpus/crop7v6_train", "adapters", "raw"):
        (R88_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R88_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    mined_doc = json.loads(MINED_JSON.read_text(encoding="utf-8"))
    idx_doc = json.loads((R68_ARTIFACTS / "historical_3model_index.json").read_text(encoding="utf-8"))
    train_entries = [e for e in idx_doc["local_non_sealed_fics_dslr_whole_boards"] if e.get("r68_role") == "train_pool"]
    assert len(train_entries) == 19

    by_class_pool: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    rand_bg_pool: List[Dict[str, Any]] = []
    shift_bg_pool: List[Dict[str, Any]] = []
    side_meta: Dict[str, Dict[str, Any]] = {}

    for e in sorted(train_entries, key=lambda x: x["side_id"]):
        sid = e["side_id"]
        assert_not_sealed_board(e["board_id"])
        assert e["board_id"] not in FORBIDDEN_IN_TRAIN
        tif_p, csv_p = Path(e["tif_path"]), Path(e["csv_path"])
        assert_not_sealed_path(tif_p)
        roi_box = compute_board_roi(tif_p, roi_pad=32, white_thresh=248)["roi_box"]
        anns = load_fics_gt(tif_p, csv_p)
        side_meta[sid] = {"img_path": tif_p, "board_id": e["board_id"], "family_id": e["family_id"]}
        gt_bbs = [a["bbox"] for a in anns]
        for a in anns:
            by_class_pool[a["label"]].append({"side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"], "family_id": e["family_id"], "label": a["label"], "bbox": a["bbox"], "source": "train_gt"})
        for nb in sample_random_bg(roi_box, gt_bbs, 8, rng):
            rand_bg_pool.append({"side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": nb, "source": "rand_bg"})
        for sb in sample_shifted_hard_bg_r76(gt_bbs, roi_box, 14, rng, iou_min=0.05, iou_max=0.35):
            shift_bg_pool.append({"side_id": sid, "img_path": str(tif_p), "board_id": e["board_id"], "family_id": e["family_id"], "label": "background", "bbox": sb, "source": "shift_bg"})

    # Collect real Stage-1 mined hard negatives and confusions
    mined_pure_pool = []
    for x in mined_doc["pure_bg"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN and assert_not_sealed_board(x["board_id"]) is None
        mined_pure_pool.append({"side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"], "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": "s1_mined_pure_bg"})

    mined_low_pool = []
    for x in mined_doc["low_iou_bg"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN and assert_not_sealed_board(x["board_id"]) is None
        mined_low_pool.append({"side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"], "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": "s1_mined_low_iou_bg"})

    mined_conf_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for x in mined_doc["wrong_cls_pos"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN and assert_not_sealed_board(x["board_id"]) is None
        mined_conf_by_cls[x["label"]].append({"side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"], "family_id": x["family_id"], "label": x["label"], "bbox": x["gt_bbox_px"], "source": "s1_mined_wrong_cls"})

    augs_6 = ("orig", "rot90", "rot180", "rot270", "hflip", "vflip")
    selected: List[Dict[str, Any]] = []

    # 360 Backgrounds: prioritize real Stage-1 FPs up to 280 (at most 4x oversampling on unique mined items)
    mined_bg_all = mined_pure_pool + mined_low_pool
    q_real_bg = min(280, len(mined_bg_all) * 4)
    if q_real_bg > 0:
        q_p = min(len(mined_pure_pool) * 4, int(round(q_real_bg * 0.75)))
        q_l = min(len(mined_low_pool) * 4, q_real_bg - q_p)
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

    # 1,080 Balanced Positives (weak classes heavily weighted + Stage-1 real confusions prioritized)
    pos_quotas = {"capacitor": 165, "resistor": 165, "ic": 165, "diode": 195, "inductor": 185, "transistor": 205}
    for cls, q in pos_quotas.items():
        cpool = mined_conf_by_cls[cls]
        q_conf = min(q // 3, len(cpool) * 3) if cpool else 0
        if q_conf > 0:
            selected.extend(select_stratified_with_augs(cpool, q_conf, rng, augs=augs_6))
        selected.extend(select_stratified_with_augs(by_class_pool[cls], q - q_conf, rng, augs=augs_6))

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
                out_p = R88_CACHE / "corpus" / "crop7v6_train" / f"tr88_{idx:04d}_{it['board_id']}_{it['label']}_{it['aug']}.png"
                if not out_p.is_file():
                    render_redbox_crop_v5(
                        rgb, bb, out_size=448, context_scale=1.8, min_side=96.0, aug=it["aug"], box_expand=0.0, box_width=3, bright_factor=bf, contrast_factor=cf
                    ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr88_{idx:04d}",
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

    corpus_p = R88_CACHE / "corpus" / "crop7_v6_hardmine_1440.json"
    stats = {
        "total": len(crop_records),
        "class_counts": dict(sorted(class_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "render_params": {"out_size": 448, "context_scale": 1.8, "min_side": 96.0, "box_expand": 0.0, "box_width": 3},
    }
    corpus_p.write_text(json.dumps({"schema_version": "r88_crop7v6_1440_v1", "seed": SEED, "stats": stats, "crops": crop_records}, indent=2), encoding="utf-8")

    ds_probe_meta = json.loads((R88_CACHE / "raw" / "r88_ds_spatial_probe_meta.json").read_text(encoding="utf-8"))
    s101_meta = json.loads(R80_S101_META.read_text(encoding="utf-8"))
    protocol = {
        "schema_version": "r88_protocol_v1",
        "round": "phase1_round88",
        "status": "FROZEN_PRE_EXECUTION",
        "tracks": {
            "track_a_deepseek_frozen_vision_probe": {
                "hypothesis": "If DeepSeek-VL-1.3B dense collapse stems from LLM-side spatial decoding rather than vision collapse, a lightweight linear/MLP readout on frozen 24x24 spatial tokens will recover bbox coordinates substantially above shuffled-patch, shuffled-image, and random-label controls.",
                "diagnostic_probe_not_native_detection": True,
                "preds_sha256": ds_probe_meta["preds_sha256"],
            },
            "track_b_qwen3_hardmine_crop7v6": {
                "hypothesis": "Warm-starting Crop7-v4 s101 on real Stage-1 mined hard backgrounds (pure/low-IoU FPs) plus real confusion/weak-class crops reduces Stage-2 pure_background_lt01 FPs and lifts weak-class Macro-F1 without degrading Micro-F1 on frozen 607 proposals.",
                "warmstart_from": "R80 qwen3_crop7_v4_s101",
                "warmstart_lora_sha256": s101_meta["lora_sha256"],
                "eval_v4_rot4_sha256": file_sha256(R84_V4_ROT4_IN),
                "corpus_sha256": file_sha256(corpus_p),
                "corpus_stats": stats,
            },
            "track_c_qwen2_oracle_decomposition": {
                "hypothesis": "Symmetric Oracle decomposition on Qwen2's 550 Stage-1 proposals quantifies whether Qwen2's gap vs Qwen3 is dominated by Stage-1 geometry miss or Stage-2 classification.",
                "qwen2_550_inputs_sha256": file_sha256(R81_Q2_550_IN),
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R88_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "PREPARE_R88_CROP7V6_OK", "stats": stats}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
