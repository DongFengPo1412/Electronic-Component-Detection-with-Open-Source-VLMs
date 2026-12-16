"""Round 93 Step 1: Build Matched-Scale 448x448 Qwen2 Stage-1 Sub-Tile Corpus (960 sub-tiles)
from R75 q3_s1_train_600.json (strictly pure-train, zero sealed/eval boards),
verify R76/R81/R91/R89 artifacts, and freeze R93 protocol.json.
CRITICAL: NEVER add Qwen3 dependency-overlay to sys.path.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
R80_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R76_SCRIPTS, R80_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from dslr_lib_r70 import TileSpec, inverse_map_box_from_tile  # noqa: E402
from prepare_r80_crop7v4 import FORBIDDEN_IN_TRAIN  # noqa: E402
from run_qwen2_s1_600_r76 import QWEN2_NATIVE_PROMPT, format_qwen2_native  # noqa: E402

R75_TRAIN_600 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\q3_s1_train_600.json")
R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R81_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
R91_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\adapters\qwen2_r91_crop7v6")
R91_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_crop7v6_train_meta.json")
R89_SUB448_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213\inputs\r89_q2_s20_sub448_inputs_only.json")

R93_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213")
R93_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round93-20261213")
SEED = 93
QUADS = (("q00", 0, 0), ("q01", 320, 0), ("q10", 0, 320), ("q11", 320, 320))


def project_parent_box_to_sub448(norm_box: List[float], dx: int, dy: int, tile_size: float = 768.0, sub_size: float = 448.0) -> List[int] | None:
    x1 = float(norm_box[0]) / 1000.0 * tile_size
    y1 = float(norm_box[1]) / 1000.0 * tile_size
    x2 = float(norm_box[2]) / 1000.0 * tile_size
    y2 = float(norm_box[3]) / 1000.0 * tile_size
    orig_area = max(1e-6, (x2 - x1) * (y2 - y1))
    cx1, cy1 = max(float(dx), x1), max(float(dy), y1)
    cx2, cy2 = min(float(dx) + sub_size, x2), min(float(dy) + sub_size, y2)
    cw, ch = cx2 - cx1, cy2 - cy1
    if cw < 6.0 or ch < 6.0:
        return None
    if (cw * ch) / orig_area < 0.40:
        return None
    nx1 = max(0, min(1000, int(round((cx1 - dx) / sub_size * 1000.0))))
    ny1 = max(0, min(1000, int(round((cy1 - dy) / sub_size * 1000.0))))
    nx2 = max(0, min(1000, int(round((cx2 - dx) / sub_size * 1000.0))))
    ny2 = max(0, min(1000, int(round((cy2 - dy) / sub_size * 1000.0))))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [nx1, ny1, nx2, ny2]


def unit_test_sub448_train_box_mapping() -> None:
    # Global tile roi (1000, 2000) -> 768px box [500,500,625,625] = parent px [384, 384, 480, 480] = global [1384, 2384, 1480, 2480]
    proj = project_parent_box_to_sub448([500, 500, 625, 625], dx=320, dy=320, tile_size=768.0, sub_size=448.0)
    assert proj == [143, 143, 357, 357], f"Unexpected projection: {proj}"
    sub_br = TileSpec(
        tile_index=3, row=1, col=1,
        roi_x1=1320, roi_y1=2320, roi_x2=1768, roi_y2=2768,
        valid_w=448, valid_h=448, tile_size=448,
        own_gx1=1384.0, own_gy1=2384.0, own_gx2=1691.0, own_gy2=2691.0,
        is_last_col=False, is_last_row=False,
    )
    gbb = inverse_map_box_from_tile(proj, sub_br)["bbox"]
    expected = [1384.0, 2384.0, 1480.0, 2480.0]
    assert all(abs(a - b) < 2.0 for a, b in zip(gbb, expected)), f"Round-trip error: {gbb} vs {expected}"
    print("UNIT_TEST_SUB448_TRAIN_BOX_MAPPING_OK", flush=True)


def _round_robin_pick(candidates: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_fam[c["family_id"]].append(c)
    fams = sorted(by_fam.keys())
    idx = {f: 0 for f in fams}
    picked: List[Dict[str, Any]] = []
    while len(picked) < k:
        prog = False
        for f in fams:
            if len(picked) >= k:
                break
            if idx[f] < len(by_fam[f]):
                picked.append(by_fam[f][idx[f]])
                idx[f] += 1
                prog = True
        if not prog:
            break
    return picked


def main() -> None:
    t0 = time.perf_counter()
    unit_test_sub448_train_box_mapping()
    for sub in ("corpus/q2_sub448_train", "adapters", "raw", "inputs"):
        (R93_CACHE / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("preds",):
        (R93_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    # Verify frozen Qwen2 adapters & R89 eval subtiles
    for ad_dir, meta_p, tag in (
        (R76_S1_ADAPTER, R76_S1_META, "r76_s1"),
        (R81_S2_ADAPTER, R81_S2_META, "r81_v4"),
        (R91_S2_ADAPTER, R91_S2_META, "r91_v6"),
    ):
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        assert file_sha256(ad_dir / "adapter_model.safetensors") == m["lora_sha256"], f"LoRA SHA mismatch on {tag}"
        assert file_sha256(ad_dir / "visual_merger_bf16.safetensors") == m["merger_sha256"], f"Merger SHA mismatch on {tag}"

    eval_doc = json.loads(R89_SUB448_IN.read_text(encoding="utf-8"))
    assert eval_doc.get("gt_included") is False and len(eval_doc["subtiles"]) == 140

    # Slice all 600 pure-train tiles into 2x2 448px sub-tiles
    rows_600 = json.loads(R75_TRAIN_600.read_text(encoding="utf-8"))["rows"]
    assert len(rows_600) == 600

    pos_cands: List[Dict[str, Any]] = []
    empty_cands: List[Dict[str, Any]] = []
    for r in rows_600:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])
        ip = Path(r["image_path"])
        assert_not_sealed_path(ip)
        tsize = float(r.get("tile_size", 768))
        for qtag, dx, dy in QUADS:
            sub_boxes = []
            small_cnt = 0
            weak_cnt = 0
            for b in r["boxes"]:
                nb = b["bbox_2d"]
                orig_px_max = max((nb[2] - nb[0]) * tsize / 1000.0, (nb[3] - nb[1]) * tsize / 1000.0)
                pb = project_parent_box_to_sub448(nb, dx=dx, dy=dy, tile_size=tsize, sub_size=448.0)
                if pb is not None:
                    sub_boxes.append({"bbox_2d": pb, "label": b["label"]})
                    if orig_px_max < 64.0:
                        small_cnt += 1
                    if b["label"] in ("transistor", "diode", "inductor"):
                        weak_cnt += 1
            sub_boxes.sort(key=lambda x: (x["bbox_2d"][1], x["bbox_2d"][0], x["bbox_2d"][2], x["bbox_2d"][3], x["label"]))
            if len(sub_boxes) > 16:
                continue  # cap >16 boxes to prevent 512-token SFT truncation
            item = {
                "sub_id": f"{r['id']}_{qtag}",
                "parent_tile_id": r["id"],
                "quad": qtag,
                "dx": dx,
                "dy": dy,
                "board_id": r["board_id"],
                "side_id": r["side_id"],
                "family_id": r["family_id"],
                "parent_image_path": str(ip),
                "boxes": sub_boxes,
                "small_cnt": small_cnt,
                "weak_cnt": weak_cnt,
                "target": format_qwen2_native(sub_boxes),
            }
            if sub_boxes:
                pos_cands.append(item)
            else:
                empty_cands.append(item)

    rng = random.Random(SEED)
    # Prioritize positives with weak classes and small (<64px) objects, stratified across families
    rng.shuffle(pos_cands)
    pos_cands.sort(key=lambda x: (-(1 if x["weak_cnt"] > 0 else 0), -min(x["small_cnt"], 6), -len(x["boxes"]), x["sub_id"]))
    rng.shuffle(empty_cands)
    empty_cands.sort(key=lambda x: x["sub_id"])

    chosen_pos = _round_robin_pick(pos_cands, 816)
    chosen_empty = _round_robin_pick(empty_cands, 144)
    assert len(chosen_pos) == 816 and len(chosen_empty) == 144, f"Shortfall: pos={len(chosen_pos)} empty={len(chosen_empty)}"
    selected = chosen_pos + chosen_empty
    rng.shuffle(selected)

    by_parent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in selected:
        by_parent[it["parent_image_path"]].append(it)

    cls_counts: Counter = Counter()
    fam_counts: Counter = Counter()
    corpus_rows: List[Dict[str, Any]] = []
    for p_path, items in sorted(by_parent.items()):
        with Image.open(p_path) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (768, 768)
            for it in items:
                out_p = R93_CACHE / "corpus" / "q2_sub448_train" / f"{it['sub_id']}.png"
                if not out_p.is_file():
                    rgb.crop((it["dx"], it["dy"], it["dx"] + 448, it["dy"] + 448)).save(out_p, format="PNG")
                for b in it["boxes"]:
                    cls_counts[b["label"]] += 1
                fam_counts[it["family_id"]] += 1
                corpus_rows.append({
                    "id": it["sub_id"],
                    "parent_tile_id": it["parent_tile_id"],
                    "board_id": it["board_id"],
                    "side_id": it["side_id"],
                    "family_id": it["family_id"],
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                    "prompt": QWEN2_NATIVE_PROMPT,
                    "target": it["target"],
                    "box_count": len(it["boxes"]),
                    "is_empty": len(it["boxes"]) == 0,
                    "boxes": it["boxes"],
                })

    # Re-shuffle deterministic final order
    rng2 = random.Random(SEED)
    rng2.shuffle(corpus_rows)
    corpus_p = R93_CACHE / "corpus" / "q2_s1_sub448_train_960.json"
    stats = {
        "total": len(corpus_rows),
        "pos": len(chosen_pos),
        "empty": len(chosen_empty),
        "total_boxes": sum(r["box_count"] for r in corpus_rows),
        "class_counts": dict(sorted(cls_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
    }
    corpus_p.write_text(json.dumps({"schema_version": "r93_q2_s1_sub448_960_v1", "stats": stats, "rows": corpus_rows}, indent=2), encoding="utf-8")

    protocol = {
        "schema_version": "r93_protocol_v1",
        "round": "phase1_round93",
        "status": "PRE_REGISTERED",
        "goal": (
            "Attack Qwen2-VL-2B's true Stage-1 small-object (<64px) recall bottleneck via matched-scale 448x448 "
            "Stage-1 warm-start fine-tuning (qwen2_r93_s1_sub448), evaluate on frozen 140 s20_front sub-tiles with "
            "frozen R81 v4 & R91 v6 Rot4 Stage-2, plus a pure-VLM Qwen2 Multi-Scale Pyramid (T768 + Sub448 Union)."
        ),
        "warmstart_s1_from": str(R76_S1_ADAPTER),
        "eval_subtiles_path": str(R89_SUB448_IN),
        "eval_subtiles_sha256": file_sha256(R89_SUB448_IN),
        "corpus": {"path": str(corpus_p), "sha256": file_sha256(corpus_p), "stats": stats},
        "hypotheses": {
            "H1_s1_recall": "qwen2_r93_s1_sub448 lifts s20_front Stage-1 GeomTP from 26/111 (T768) / 35/111 (R89 zero-shot) to >= 48/111, and <64px GeomTP from 6/65 (T768) / 11/65 (R89) to >= 22/65.",
            "H2_end2end": "Pairing qwen2_r93_s1_sub448 (or T768+Sub448 Union) with R91 qwen2_r91_crop7v6 (Rot4) lifts s20_front Micro-F1 from 0.2750 / 0.2951 to >= 0.360.",
        },
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS | {"s31", "s31_front"}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (R93_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_R93_Q2_SUB448_OK train={stats['total']} pos={stats['pos']} empty={stats['empty']} eval_subtiles=140 boxes={stats['total_boxes']}")


if __name__ == "__main__":
    main()
