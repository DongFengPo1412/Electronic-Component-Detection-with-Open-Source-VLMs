"""Round 97 Step 2b: Build Wide-Context Silkscreen-Aware Crop7-v8 Corpus (1,680 crops:
504px, context_scale=2.6, min_side=128.0, box_expand=0.05, box_width=2, CROP7_V8_WIDE_PROMPT)
+ render GT-free 2,428 wide-context Rot4 eval views for frozen 607 proposals
+ freeze R97 protocol.json (zero GT read).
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
from prepare_r84_corpora import SIDE_TIF_MAP, render_redbox_crop_v5  # noqa: E402

R68_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
R84_V5_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v5_rot4_inputs_only.json")
R88_MINED_JSON = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213\corpus\r88_mined_stage1_hard_examples.json")
R92_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\adapters\qwen3_r92_crop7v7")
R92_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round92-20261213\raw\r92_crop7v7_train_meta.json")

R97_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round97-20261213")
R97_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round97-20261213")
R97_MINED = R97_CACHE / "corpus" / "r97_q3_s2_mined_weak_confusions.json"
SEED = 97

CROP7_V8_WIDE_PROMPT = (
    "Classify the electronic component inside the red box in this wide-context PCB crop. "
    "Inspect BOTH the component body/leads AND nearby PCB silkscreen reference designators "
    "(C=capacitor, R=resistor, L/FB=inductor, D/CR=diode, Q=transistor, U/IC=ic): "
    "capacitor (tan/brown ceramic block, cylindrical electrolytic, or C-labeled part), "
    "resistor (flat rectangular chip with digits/bands, or R-labeled part), "
    "inductor (wire coil, ferrite bead, chunky square shielded power inductor with digits like 4R7/100/220, or L/FB-labeled part), "
    "diode (2-terminal cylindrical/SMA/SMB/SOD package with cathode stripe, 3-pin dual diode, or D/CR-labeled part), "
    "transistor (3-terminal SOT-23/SOT-223/DPAK/TO-252/TO-220 or Q-labeled power MOSFET/SO-8 transistor), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip with U/IC label, excluding Q-labeled MOSFETs and D-labeled diodes), "
    "or background (empty PCB, trace, via, pad, or severely misaligned box). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("corpus/crop7v8_wide_train", "adapters", "raw", "inputs/r97_607_v8_wide_rot4_crops"):
        (R97_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R97_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    r92_m = json.loads(R92_META.read_text(encoding="utf-8"))
    assert file_sha256(R92_ADAPTER / "adapter_model.safetensors") == r92_m["lora_sha256"]

    rng = random.Random(SEED)
    s1_mined = json.loads(R88_MINED_JSON.read_text(encoding="utf-8"))
    s2_mined = json.loads(R97_MINED.read_text(encoding="utf-8"))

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

    mined_pure_pool = [
        {
            "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": "s1_mined_pure_bg",
        }
        for x in s1_mined["pure_bg"]
        if x["board_id"] not in FORBIDDEN_IN_TRAIN
    ]
    mined_low_pool = [
        {
            "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": "background", "bbox": x["bbox_px"], "source": "s1_mined_low_iou_bg",
        }
        for x in s1_mined["low_iou_bg"]
        if x["board_id"] not in FORBIDDEN_IN_TRAIN
    ]

    s1_wrong_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for x in s1_mined["wrong_cls_pos"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(x["board_id"])
        s1_wrong_by_cls[x["label"]].append({
            "side_id": x["tile_id"], "img_path": x["image_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": x["label"], "bbox": x["gt_bbox_px"], "source": "s1_mined_wrong_cls",
        })

    s2_weak_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for x in s2_mined["hard_confusions"]:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(x["board_id"])
        assert_not_sealed_path(Path(x["tif_path"]))
        s2_weak_by_cls[x["gt_label"]].append({
            "side_id": x["side_id"], "img_path": x["tif_path"], "board_id": x["board_id"],
            "family_id": x["family_id"], "label": x["gt_label"], "bbox": x["bbox"], "source": "s2_self_mined_weak",
        })

    augs_6 = ("orig", "rot90", "rot180", "rot270", "hflip", "vflip")
    selected: List[Dict[str, Any]] = []

    # 360 Backgrounds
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

    # 1,320 Foregrounds: boost weak + IC with S2 self-mined confusions + S1 mined + full train_gt
    fg_quotas = {"inductor": 240, "diode": 240, "transistor": 240, "ic": 240, "capacitor": 180, "resistor": 180}
    for cls, q in fg_quotas.items():
        used = 0
        if cls in ("inductor", "diode", "transistor", "ic"):
            s2p = s2_weak_by_cls[cls]
            q_s2 = min(100, len(s2p) * 4) if s2p else 0
            if q_s2 > 0:
                selected.extend(select_stratified_with_augs(s2p, q_s2, rng, augs=augs_6))
                used += q_s2
            s1p = s1_wrong_by_cls[cls]
            q_s1 = min(50, q - used, len(s1p) * 3) if s1p else 0
            if q_s1 > 0:
                selected.extend(select_stratified_with_augs(s1p, q_s1, rng, augs=augs_6))
                used += q_s1
        else:
            s1p = s1_wrong_by_cls[cls]
            q_s1 = min(60, len(s1p) * 3) if s1p else 0
            if q_s1 > 0:
                selected.extend(select_stratified_with_augs(s1p, q_s1, rng, augs=augs_6))
                used += q_s1
        rem_q = q - used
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
                if it["label"] != "background" and (idx % 2 == 1):
                    bb, _ = jitter_bbox_realistic(bb, iw, ih, rng)
                bf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                cf = rng.uniform(0.90, 1.10) if (idx % 5 in (1, 3)) else 1.0
                out_p = R97_CACHE / "corpus" / "crop7v8_wide_train" / f"tr97_{idx:04d}_{it['board_id']}_{it['label']}_{it['aug']}.png"
                if not out_p.is_file():
                    render_redbox_crop_v5(
                        rgb, bb, out_size=504, context_scale=2.6, min_side=128.0, aug=it["aug"],
                        box_expand=0.05, box_width=2, bright_factor=bf, contrast_factor=cf,
                    ).save(out_p, format="PNG")
                crop_records[idx] = {
                    "crop_id": f"tr97_{idx:04d}",
                    "side_id": it["side_id"], "board_id": it["board_id"], "family_id": it["family_id"],
                    "label": it["label"], "source": it["source"], "aug": it["aug"],
                    "image_path": str(out_p), "image_sha256": file_sha256(out_p),
                    "prompt": CROP7_V8_WIDE_PROMPT, "target_label": it["label"],
                }
                class_counts[it["label"]] += 1
                source_counts[it["source"]] += 1

    corpus_p = R97_CACHE / "corpus" / "crop7_v8_wide_504_1680.json"
    stats = {
        "total": len(crop_records),
        "class_counts": dict(sorted(class_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "render_params": {"out_size": 504, "context_scale": 2.6, "min_side": 128.0, "box_expand": 0.05, "box_width": 2},
    }
    corpus_p.write_text(json.dumps({"schema_version": "r97_crop7v8_wide_504_1680_v1", "seed": SEED, "stats": stats, "crops": crop_records}, indent=2), encoding="utf-8")

    # Render 2,428 GT-free wide-context Rot4 eval views for frozen 607 proposals
    v5_in = json.loads(R84_V5_ROT4_IN.read_text(encoding="utf-8"))
    assert v5_in.get("gt_included") is False and len(v5_in["proposals"]) == 607
    props_607 = v5_in["proposals"]
    props_by_side: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props_607:
        assert_not_sealed_board(p["board_id"])
        props_by_side[p["side_id"]].append(p)

    eval_views: List[Dict[str, Any]] = []
    crops_dir = R97_CACHE / "inputs" / "r97_607_v8_wide_rot4_crops"
    for sid, sp in sorted(props_by_side.items()):
        tif_p = SIDE_TIF_MAP[sid]
        assert_not_sealed_path(tif_p)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for p in sp:
                cid = p["crop_id"]
                for rot_tag in ("orig", "rot90", "rot180", "rot270"):
                    vp = crops_dir / f"{cid}__{rot_tag}.png"
                    if not vp.is_file():
                        render_redbox_crop_v5(
                            board_rgb, p["bbox"], out_size=504, context_scale=2.6, min_side=128.0, aug=rot_tag, box_expand=0.05, box_width=2
                        ).save(vp, format="PNG")
                    eval_views.append({
                        "view_id": f"{cid}__{rot_tag}", "crop_id": cid, "view": rot_tag,
                        "side_id": p["side_id"], "board_id": p["board_id"],
                        "orig_label": p["orig_label"], "bbox": p["bbox"],
                        "image_path": str(vp), "image_sha256": file_sha256(vp),
                    })
    assert len(eval_views) == 2428

    eval_in_p = R97_CACHE / "inputs" / "r97_607_v8_wide_rot4_inputs_only.json"
    eval_in_p.write_text(
        json.dumps({"schema_version": "r97_607_v8_wide_rot4_v1", "gt_included": False, "proposals": props_607, "views": eval_views}, indent=2),
        encoding="utf-8",
    )

    protocol = {
        "schema_version": "r97_protocol_v1",
        "round": "phase1_round97",
        "status": "PRE_REGISTERED",
        "goal": (
            "Attack Qwen3-VL-2B weak-class Stage-2 bottleneck (inductor/diode/transistor -> ic) via Stage-2 self-hard-mining "
            "on 355 pure-train components + wide-context silkscreen-aware Crop7-v8 (504px ctx=2.6, box_expand=0.05, box_width=2)."
        ),
        "warmstart_from": "R92 qwen3_r92_crop7v7",
        "warmstart_lora_sha256": r92_m["lora_sha256"],
        "s2_mine_stats": {"wrong": s2_mined["wrong"], "low_conf": s2_mined["low_conf"], "hard_total": s2_mined["hard_total"], "by_cls": s2_mined["hard_by_gt_label"]},
        "corpus": {"path": str(corpus_p), "sha256": file_sha256(corpus_p), "stats": stats},
        "eval_inputs": {"path": str(eval_in_p), "sha256": file_sha256(eval_in_p), "views": 2428},
        "hypotheses": {
            "H1_weak_and_macro": (
                "qwen3_r97_v8_wide_rot4 and multi-context ensembles (v6+v8, v6+v7+v8, v6_3seed+v7+v8) raise weak-class TP "
                "(ind/dio/tra) and Macro-F1 above R92 v6s101_v7_dualscale_8v (0.5728) while keeping Micro-F1 >= 0.795 and pure_bg_fp <= 25."
            ),
            "H2_prob_shift_boundary": (
                "Quantify per-item p(true) vs p(ic) across v6 -> v7 -> v8_wide on all 34 covered weak GT to isolate package visual "
                "ambiguity vs training-pool diversity."
            ),
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R97_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R97_CROP7V8_WIDE_OK crops=1680 eval_views=2428 sources={stats['source_counts']}")


if __name__ == "__main__":
    main()
