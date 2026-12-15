"""Prepare Round 87 Inputs & Freeze Pre-Execution Protocol (no sealed GT read):
1. Track A: Verify frozen R84 2,428-view v4_rot4 inputs and R80 3-seed adapters (s101, s202, s303).
2. Track B: Render 4-view (448px, ctx=1.8, box_width=3) rotated crops for R82 BF16 Stage-1 FPIC12 161 proposals -> 644 views.
3. Track C: Build class-balanced, warm-start-ready pure-train NL v2 corpus (960 pairs from R75 600 train tiles).
4. Freeze artifacts/protocol.json.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256  # noqa: E402
from prepare_r78_nl_corpora import FORBIDDEN_IN_TRAIN, filter_boxes, prompt_for_spec  # noqa: E402
from prepare_r84_corpora import render_redbox_crop_v5  # noqa: E402

R75_TRAIN_600 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\q3_s1_train_600.json")
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R78_NL_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\corpus\r78_nl_eval_60_inputs_only.json")
R80_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")
R82_FPIC_Q3_S2 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_q3_s2_inputs_only.json")
R84_V4_ROT4_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\inputs\r84_607_v4_rot4_inputs_only.json")
R84_V4_ROT4_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v4_rot4_calls.jsonl")
R84_V5_ROT4_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\raw\r84_v5_rot4_calls.jsonl")

R87_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round87-20261213")
R87_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round87-20261213")
SEED = 87


def build_fpic12_bf16_rot4() -> Dict[str, Any]:
    win_doc = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))
    prop_doc = json.loads(R82_FPIC_Q3_S2.read_text(encoding="utf-8"))
    assert win_doc.get("gt_included") is False and prop_doc.get("gt_included") is False
    assert len(win_doc["windows"]) == 12
    props = prop_doc["proposals"]
    assert len(props) == 161, f"Expected 161 R82 FPIC12 proposals, got {len(props)}"

    win_by_id = {w["window_id"]: w for w in win_doc["windows"]}
    out_dir = R87_CACHE / "inputs" / "fpic12_bf16_rot4"
    out_dir.mkdir(parents=True, exist_ok=True)

    views: List[Dict[str, Any]] = []
    by_win: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in props:
        assert p["family"] not in FORBIDDEN_SEALED_BOARDS
        by_win[p["window_id"]].append(p)

    for wid in sorted(by_win.keys()):
        w = win_by_id[wid]
        ip = Path(w["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == w["image_sha256"]
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            for p in by_win[wid]:
                cid = p["crop_id"]
                for view_tag in ("orig", "rot90", "rot180", "rot270"):
                    cp = out_dir / f"{cid}__{view_tag}.png"
                    if not cp.is_file():
                        render_redbox_crop_v5(
                            rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=view_tag, box_expand=0.0, box_width=3
                        ).save(cp, format="PNG")
                    views.append(
                        {
                            "view_id": f"{cid}__{view_tag}",
                            "crop_id": cid,
                            "view": view_tag,
                            "case_id": p["case_id"],
                            "window_id": wid,
                            "family": p["family"],
                            "orig_label": p["orig_label"],
                            "bbox": p["bbox"],
                            "score": p.get("score", 1.0),
                            "image_path": str(cp),
                            "image_sha256": file_sha256(cp),
                        }
                    )

    assert len(views) == 644
    out_json = R87_CACHE / "inputs" / "r87_fpic12_bf16_rot4_inputs_only.json"
    out_json.write_text(
        json.dumps(
            {
                "schema_version": "r87_fpic12_bf16_rot4_v1",
                "gt_included": False,
                "proposals_count": len(props),
                "views_count": len(views),
                "proposals": props,
                "views": views,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"proposals_count": len(props), "views_count": len(views), "inputs_sha256": file_sha256(out_json)}


def build_nl_train_v2_960(rng: random.Random) -> Dict[str, Any]:
    src_rows = json.loads(R75_TRAIN_600.read_text(encoding="utf-8"))["rows"]
    assert len(src_rows) == 600
    sha_cache: Dict[str, str] = {}
    for r in src_rows:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])
        ip = Path(r["image_path"])
        assert_not_sealed_path(ip)
        sha_cache[r["image_path"]] = file_sha256(ip)

    nonempty = [r for r in src_rows if len(r["boxes"]) > 0]
    empty = [r for r in src_rows if len(r["boxes"]) == 0]
    multi_cls = [r for r in nonempty if len({b["label"] for b in r["boxes"]}) >= 2]
    nl_rows: List[Dict[str, Any]] = []

    def add_ex(row: Dict[str, Any], qtype: str, allowed: Sequence[str], reg: Optional[str], lang: str, excl: Optional[str] = None) -> None:
        filtered = filter_boxes(row["boxes"], allowed, reg)
        clean_boxes = [{"bbox_2d": b["bbox_2d"], "label": b["label"]} for b in filtered]
        nl_rows.append(
            {
                "id": f"nl87_{len(nl_rows):04d}",
                "src_tile_id": row["id"],
                "board_id": row["board_id"],
                "side_id": row["side_id"],
                "family_id": row["family_id"],
                "image_path": row["image_path"],
                "image_sha256": sha_cache[row["image_path"]],
                "query_type": qtype,
                "lang": lang,
                "allowed_classes": list(allowed),
                "region_half": reg,
                "prompt": prompt_for_spec(qtype, allowed, excluded_cls=excl, region_half=reg, lang=lang, is_qwen2=False),
                "target": json.dumps(clean_boxes, separators=(",", ":")),
                "box_count": len(clean_boxes),
            }
        )

    # 1. 160 all_6class (20 empty + 140 nonempty)
    e_pool = list(empty)
    ne_pool = list(nonempty)
    rng.shuffle(e_pool)
    rng.shuffle(ne_pool)
    for idx, r in enumerate(e_pool[:20] + ne_pool[:140]):
        add_ex(r, "all_6class", CANONICAL_SIX, None, "zh" if idx % 4 == 0 else "en")

    # 2. 200 single_present (class-balanced round-robin across 6 classes, guaranteed box_count >= 1)
    by_cls_tiles: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for r in nonempty:
        for c in sorted({b["label"] for b in r["boxes"]}):
            by_cls_tiles[c].append(r)
    for c in CANONICAL_SIX:
        rng.shuffle(by_cls_tiles[c])
    single_quotas = {"capacitor": 42, "resistor": 42, "ic": 36, "diode": 30, "inductor": 26, "transistor": 24}
    chosen_single: List[Tuple[Dict[str, Any], str]] = []
    for c in CANONICAL_SIX:
        pool = by_cls_tiles[c]
        q = single_quotas[c]
        for k in range(q):
            chosen_single.append((pool[k % len(pool)], c))
    rng.shuffle(chosen_single)
    for idx, (r, c) in enumerate(chosen_single):
        add_ex(r, "single_present", [c], None, "zh" if idx % 3 == 0 else "en")

    # 3. 120 absent_null (class-balanced absent queries on nonempty tiles -> box_count == 0)
    absent_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for r in nonempty:
        pres = {b["label"] for b in r["boxes"]}
        for c in CANONICAL_SIX:
            if c not in pres:
                absent_by_cls[c].append(r)
    for c in CANONICAL_SIX:
        rng.shuffle(absent_by_cls[c])
    abs_picks: List[Tuple[Dict[str, Any], str]] = []
    for c in CANONICAL_SIX:
        pool = absent_by_cls[c]
        for k in range(20):
            abs_picks.append((pool[k % len(pool)], c))
    rng.shuffle(abs_picks)
    for idx, (r, c) in enumerate(abs_picks):
        add_ex(r, "absent_null", [c], None, "zh" if idx % 3 == 0 else "en")

    # 4. 160 exclusion (guaranteed box_count >= 1, balanced excluded class)
    excl_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CANONICAL_SIX}
    for r in multi_cls:
        pres = sorted({b["label"] for b in r["boxes"]})
        for c in pres:
            excl_by_cls[c].append(r)
    for c in CANONICAL_SIX:
        rng.shuffle(excl_by_cls[c])
    excl_picks: List[Tuple[Dict[str, Any], str]] = []
    cls_cycle = ("capacitor", "resistor", "ic", "diode", "inductor", "transistor")
    idx_ptr = {c: 0 for c in CANONICAL_SIX}
    ci = 0
    while len(excl_picks) < 160:
        c = cls_cycle[ci % len(cls_cycle)]
        ci += 1
        pool = excl_by_cls[c]
        if not pool:
            continue
        r = pool[idx_ptr[c] % len(pool)]
        idx_ptr[c] += 1
        excl_picks.append((r, c))
    for idx, (r, excl) in enumerate(excl_picks):
        allowed = [c for c in CANONICAL_SIX if c != excl]
        add_ex(r, "exclusion", allowed, None, "zh" if idx % 3 == 0 else "en", excl=excl)

    # 5. 120 multi_subset (2-class present pairs, box_count >= 1, 50% ZH / 50% EN)
    rng.shuffle(multi_cls)
    for idx in range(120):
        r = multi_cls[idx % len(multi_cls)]
        pres = sorted({b["label"] for b in r["boxes"]})
        c1, c2 = sorted(rng.sample(pres, 2))
        add_ex(r, "multi_subset", [c1, c2], None, "zh" if idx % 2 == 0 else "en")

    # 6. 200 region_half: 160 nonempty (40 per half) + 40 empty-half (10 per half)
    halves = ("left", "right", "top", "bottom")
    for h in halves:
        pos_h = [r for r in nonempty if len(filter_boxes(r["boxes"], CANONICAL_SIX, h)) > 0]
        neg_h = [r for r in nonempty if len(filter_boxes(r["boxes"], CANONICAL_SIX, h)) == 0]
        rng.shuffle(pos_h)
        rng.shuffle(neg_h)
        for idx in range(40):
            r = pos_h[idx % len(pos_h)]
            add_ex(r, "region_half", CANONICAL_SIX, h, "zh" if idx % 3 == 0 else "en")
        for idx in range(10):
            r = neg_h[idx % len(neg_h)]
            add_ex(r, "region_half", CANONICAL_SIX, h, "zh" if idx % 3 == 0 else "en")

    assert len(nl_rows) == 960, f"Expected 960 NL rows, got {len(nl_rows)}"
    rng.shuffle(nl_rows)
    for i, r in enumerate(nl_rows):
        r["id"] = f"nl87_{i:04d}"

    qtype_counts = Counter(r["query_type"] for r in nl_rows)
    lang_counts = Counter(r["lang"] for r in nl_rows)
    empty_count = sum(1 for r in nl_rows if r["box_count"] == 0)
    single_cls_counts = Counter(r["allowed_classes"][0] for r in nl_rows if r["query_type"] == "single_present")
    reg_nonempty = Counter((r["region_half"], r["box_count"] > 0) for r in nl_rows if r["query_type"] == "region_half")

    out_p = R87_CACHE / "corpus" / "q3_nl_train_v2_960.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "total": len(nl_rows),
        "empty_targets": empty_count,
        "empty_ratio": round(empty_count / len(nl_rows), 4),
        "query_type_counts": dict(sorted(qtype_counts.items())),
        "lang_counts": dict(sorted(lang_counts.items())),
        "single_present_class_counts": dict(sorted(single_cls_counts.items())),
        "unique_tiles_per_class_available": {c: len(by_cls_tiles[c]) for c in CANONICAL_SIX},
        "region_half_balance": {f"{h}_{ne}": reg_nonempty[(h, ne)] for h in halves for ne in (True, False)},
    }
    out_p.write_text(json.dumps({"schema_version": "r87_nl_train_v2_960_v1", "seed": SEED, "stats": stats, "rows": nl_rows}, indent=2), encoding="utf-8")
    return {"corpus_path": str(out_p), "corpus_sha256": file_sha256(out_p), "stats": stats}


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("scripts", "corpus", "inputs", "adapters", "raw"):
        (R87_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R87_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    # Track A verification
    v4_in = json.loads(R84_V4_ROT4_IN.read_text(encoding="utf-8"))
    assert v4_in.get("gt_included") is False and len(v4_in["views"]) == 2428
    seed_meta = {}
    for s in ("s101", "s202", "s303"):
        mp = R80_CACHE / "raw" / f"r80_crop7v4_{s}_train_meta.json"
        ap = R80_CACHE / "adapters" / f"qwen3_crop7_v4_{s}" / "adapter_model.safetensors"
        m = json.loads(mp.read_text(encoding="utf-8"))
        assert file_sha256(ap) == m["lora_sha256"]
        seed_meta[s] = {"adapter_dir": str(ap.parent), "lora_sha256": m["lora_sha256"]}

    # Track B
    fpic_info = build_fpic12_bf16_rot4()

    # Track C
    nl_info = build_nl_train_v2_960(random.Random(SEED))
    nl_eval_doc = json.loads(R78_NL_IN.read_text(encoding="utf-8"))
    assert nl_eval_doc.get("gt_included") is False and len(nl_eval_doc["queries"]) == 60
    r75_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert file_sha256(R75_ADAPTER / "adapter_model.safetensors") == r75_meta["lora_sha256"]

    protocol = {
        "schema_version": "r87_protocol_v1",
        "round": "phase1_round87",
        "status": "FROZEN_PRE_EXECUTION",
        "tracks": {
            "track_a_3seed_rot4_saturation": {
                "hypothesis": "Averaging 3 independent R80 Crop7-v4 seeds (s101,s202,s303) x 4 rotations (12 views) or adding Crop7-v5 (16 views) reaches a measured plateau relative to R84/R85, yielding a 3-seed variance bound.",
                "views": 2428,
                "inputs_sha256": file_sha256(R84_V4_ROT4_IN),
                "r84_v4_s101_calls_sha256": file_sha256(R84_V4_ROT4_CALLS),
                "r84_v5_calls_sha256": file_sha256(R84_V5_ROT4_CALLS),
                "adapters": seed_meta,
            },
            "track_b_fpic12_2x2": {
                "hypothesis": "Applying Crop7-v4 Rot4-TTA on R82 BF16 FPIC12 proposals (161 props) improves zero-shot cross-domain Micro-F1/Macro-F1 over 1-view BF16 (0.3234) and confirms BF16 proposal recall drives the gap vs NF4 (0.2059/0.1993).",
                **fpic_info,
            },
            "track_c_nl_v2_warmstart": {
                "hypothesis": "Warm-starting NF4-LLM+BF16-Vis Stage-1 from R75 qwen3_s1_600 on a class-balanced, low-empty (18.75%) 960-pair NL corpus restores single_present/exclusion/region_half recall and lifts 2-stage Direct VLM NL Re-Inference above R86 (0.5313/0.5367).",
                "warmstart_adapter": str(R75_ADAPTER),
                "warmstart_lora_sha256": r75_meta["lora_sha256"],
                "lr_schedule": "cosine 8e-5 -> 1e-5, warmup 10%, 2 epochs (240 updates), bs=8 accum",
                "nl_eval_inputs_sha256": file_sha256(R78_NL_IN),
                **nl_info,
            },
            "track_d_saturation_and_oracle": {
                "hypothesis": "Per-family paired deltas, 10k-bootstrap CIs, and Oracle error decomposition quantify exact Stage-1 geometry ceiling vs Stage-2 classification/BG ceiling across R83-R87.",
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R87_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "PREPARE_R87_OK", "fpic12": fpic_info, "nl_stats": nl_info["stats"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
