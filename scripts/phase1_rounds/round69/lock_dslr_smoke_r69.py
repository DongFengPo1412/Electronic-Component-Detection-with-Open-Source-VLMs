"""GT-free global prediction reconstruction and Pre-GT SHA-256 lock for Round 69."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R69_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R69_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dslr_tiling_r69 import (
    TileSpec,
    inverse_map_box_from_whole,
    reconstruct_board_from_tile_preds,
    same_class_nms,
)

R69_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round69-20261213")
R69_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round69-20261213")
RAW_DIR = R69_CACHE / "raw"

MODEL_ORDER = ("qwen2", "deepseek", "qwen3")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    inputs_path = R69_CACHE / "dslr_smoke_inputs_only.json"
    inputs_doc = json.loads(inputs_path.read_text(encoding="utf-8"))
    assert inputs_doc.get("gt_included") is False

    boards_by_side: Dict[str, Dict[str, Any]] = {}
    tiles_by_side: Dict[str, List[TileSpec]] = {}
    for b in inputs_doc["boards"]:
        assert_not_sealed_board(b["board_id"])
        sid = b["side_id"]
        boards_by_side[sid] = b
        tiles_by_side[sid] = [
            TileSpec(
                tile_index=t["tile_index"],
                row=t["row"],
                col=t["col"],
                roi_x1=t["roi_x1"],
                roi_y1=t["roi_y1"],
                roi_x2=t["roi_x2"],
                roi_y2=t["roi_y2"],
                valid_w=t["valid_w"],
                valid_h=t["valid_h"],
                tile_size=t["tile_size"],
                own_gx1=t["own_gx1"],
                own_gy1=t["own_gy1"],
                own_gx2=t["own_gx2"],
                own_gy2=t["own_gy2"],
                is_last_col=t["is_last_col"],
                is_last_row=t["is_last_row"],
            )
            for t in b["tiles"]
        ]

    all_calls: List[Dict[str, Any]] = []
    pred_records: List[Dict[str, Any]] = []
    raw_hashes: Dict[str, str] = {}

    for m_key in MODEL_ORDER:
        calls_jsonl = RAW_DIR / f"smoke_{m_key}_calls.jsonl"
        meta_json = RAW_DIR / f"smoke_{m_key}_meta.json"
        if not calls_jsonl.is_file() or not meta_json.is_file():
            raise FileNotFoundError(f"Missing worker output for {m_key}: {calls_jsonl} / {meta_json}")
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        assert meta.get("gt_read_during_inference") is False
        raw_hashes[calls_jsonl.name] = sha256_file(calls_jsonl)
        raw_hashes[meta_json.name] = sha256_file(meta_json)

        model_calls = [
            json.loads(ln)
            for ln in calls_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        all_calls.extend(model_calls)

        by_side_mode: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
        for c in model_calls:
            by_side_mode.setdefault((c["side_id"], c["mode"]), []).append(c)

        for b in inputs_doc["boards"]:
            sid = b["side_id"]
            # W-mode reconstruction
            w_calls = by_side_mode.get((sid, "W"), [])
            assert len(w_calls) == 1, f"Expected 1 W call for {m_key}/{sid}, got {len(w_calls)}"
            w_call = w_calls[0]
            w_raw_boxes: List[Dict[str, Any]] = []
            for idx, it in enumerate(w_call["parsed_items"]):
                gb = inverse_map_box_from_whole(it["norm_box"], b["roi_box"])
                if gb is None:
                    continue
                w_raw_boxes.append(
                    {
                        "label": it["label"],
                        "bbox": gb,
                        "score": float(it.get("score", 1.0)),
                        "item_index": idx,
                    }
                )
            w_post_nms = same_class_nms(w_raw_boxes, iou_thresh=0.50)
            pred_records.append(
                {
                    "schema_version": "r69_pred_record_v1",
                    "sample_id": sid,
                    "board_id": b["board_id"],
                    "family_id": b["family_id"],
                    "model_key": m_key,
                    "model_name": meta["model_name"],
                    "mode": "W",
                    "config_id": f"{m_key}__W_roi",
                    "image_w": b["image_w"],
                    "image_h": b["image_h"],
                    "roi_box": b["roi_box"],
                    "call_count": 1,
                    "vis_tokens_total": w_call["vis_tokens"],
                    "gen_tokens_total": w_call["gen_tokens"],
                    "trunc_512_count": 1 if w_call["truncated_512"] else 0,
                    "eos_hit_count": 1 if w_call["eos_hit"] else 0,
                    "gpu_s_total": w_call["gpu_s"],
                    "stage_counts": {
                        "raw_global": len(w_raw_boxes),
                        "midline_owned": len(w_raw_boxes),
                        "post_nms": len(w_post_nms),
                        "dropped_in_padding": 0,
                    },
                    "raw_global_boxes": w_raw_boxes,
                    "predictions": w_post_nms,
                }
            )

            # T-mode reconstruction
            t_calls = by_side_mode.get((sid, "T"), [])
            assert len(t_calls) == b["tile_count"], f"Expected {b['tile_count']} T calls for {m_key}/{sid}, got {len(t_calls)}"
            tile_items = {int(c["tile_index"]): c["parsed_items"] for c in t_calls}
            rec = reconstruct_board_from_tile_preds(tiles_by_side[sid], tile_items, iou_thresh=0.50)
            pred_records.append(
                {
                    "schema_version": "r69_pred_record_v1",
                    "sample_id": sid,
                    "board_id": b["board_id"],
                    "family_id": b["family_id"],
                    "model_key": m_key,
                    "model_name": meta["model_name"],
                    "mode": "T",
                    "config_id": f"{m_key}__T_768",
                    "image_w": b["image_w"],
                    "image_h": b["image_h"],
                    "roi_box": b["roi_box"],
                    "call_count": len(t_calls),
                    "vis_tokens_total": sum(int(c["vis_tokens"]) for c in t_calls),
                    "gen_tokens_total": sum(int(c["gen_tokens"]) for c in t_calls),
                    "trunc_512_count": sum(1 for c in t_calls if c["truncated_512"]),
                    "eos_hit_count": sum(1 for c in t_calls if c["eos_hit"]),
                    "gpu_s_total": round(sum(float(c["gpu_s"]) for c in t_calls), 3),
                    "stage_counts": rec["counts"],
                    "raw_global_boxes": rec["raw_global_boxes"],
                    "midline_owned_boxes": rec["midline_owned_boxes"],
                    "predictions": rec["post_nms_boxes"],
                }
            )

    calls_out = R69_ARTIFACTS / "calls.jsonl"
    preds_out = R69_ARTIFACTS / "predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r69_pre_gt_lock_v1",
        "round": "phase1_round69",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "total_pred_records_locked": len(pred_records),
        "artifacts": {
            "calls.jsonl": {
                "path": str(calls_out),
                "bytes": calls_out.stat().st_size,
                "sha256": sha256_file(calls_out),
            },
            "predictions.jsonl": {
                "path": str(preds_out),
                "bytes": preds_out.stat().st_size,
                "sha256": sha256_file(preds_out),
            },
            "dslr_smoke_inputs_only.json": {
                "path": str(inputs_path),
                "bytes": inputs_path.stat().st_size,
                "sha256": sha256_file(inputs_path),
            },
        },
        "raw_worker_sha256": raw_hashes,
    }
    lock_path = R69_ARTIFACTS / "pre_gt_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"PRE_GT_LOCK_OK calls={len(all_calls)} pred_records={len(pred_records)} "
        f"preds_sha={lock_doc['artifacts']['predictions.jsonl']['sha256'][:16]}"
    )


if __name__ == "__main__":
    main()
