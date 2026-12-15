"""GT-free global prediction reconstruction and Pre-GT SHA-256 lock for Round 70."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(__file__).resolve().parent
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board
from dslr_lib_r70 import (
    TileSpec,
    inverse_map_box_from_tile,
    inverse_map_box_from_whole,
    reconstruct_board_from_tile_preds,
    same_class_nms,
)

R70_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213")
R70_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round70-20261213")
RAW_DIR = R70_CACHE / "raw"
MODEL_ORDER = ("qwen3", "qwen2", "deepseek")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def _to_tile_spec(t: Dict[str, Any]) -> TileSpec:
    return TileSpec(
        tile_index=int(t["tile_index"]),
        row=int(t["row"]),
        col=int(t["col"]),
        roi_x1=int(t["roi_x1"]),
        roi_y1=int(t["roi_y1"]),
        roi_x2=int(t["roi_x2"]),
        roi_y2=int(t["roi_y2"]),
        valid_w=int(t["valid_w"]),
        valid_h=int(t["valid_h"]),
        tile_size=int(t["tile_size"]),
        own_gx1=float(t["own_gx1"]),
        own_gy1=float(t["own_gy1"]),
        own_gx2=float(t["own_gx2"]),
        own_gy2=float(t["own_gy2"]),
        is_last_col=bool(t["is_last_col"]),
        is_last_row=bool(t["is_last_row"]),
    )


def main() -> None:
    inputs_path = R70_CACHE / "r70_inputs_only.json"
    inputs_doc = json.loads(inputs_path.read_text(encoding="utf-8"))
    assert inputs_doc.get("gt_included") is False

    w_boards = {b["side_id"]: b for b in inputs_doc["w_roi_6board"]}
    s20_info = inputs_doc["s20_front_t768"]
    s20_tile_specs = [_to_tile_spec(t) for t in s20_info["tiles"]]
    s20_spec_by_idx = {t.tile_index: t for t in s20_tile_specs}

    all_calls: List[Dict[str, Any]] = []
    pred_records: List[Dict[str, Any]] = []
    raw_hashes: Dict[str, str] = {}

    for mk in MODEL_ORDER:
        calls_jsonl = RAW_DIR / f"r70_{mk}_calls.jsonl"
        meta_json = RAW_DIR / f"r70_{mk}_meta.json"
        if not calls_jsonl.is_file() or not meta_json.is_file():
            raise FileNotFoundError(f"Missing R70 worker files for {mk}")
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        assert meta.get("gt_read_during_inference") is False
        raw_hashes[calls_jsonl.name] = sha256_file(calls_jsonl)
        raw_hashes[meta_json.name] = sha256_file(meta_json)

        m_calls = [json.loads(ln) for ln in calls_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_calls.extend(m_calls)

        # 1. Table A 6-board W_roi
        w_calls = {c["side_id"]: c for c in m_calls if c["workstream"] == "tableA_w_roi_6board"}
        for sid, b in w_boards.items():
            assert_not_sealed_board(b["board_id"])
            wc = w_calls[sid]
            raw_boxes: List[Dict[str, Any]] = []
            for idx, it in enumerate(wc["parsed"].get("items", [])):
                gb = inverse_map_box_from_whole(it["norm_box"], b["roi_box"])
                if gb is None:
                    continue
                raw_boxes.append({"label": it["label"], "bbox": gb, "score": float(it.get("score", 1.0)), "item_index": idx})
            post_nms = same_class_nms(raw_boxes, iou_thresh=0.50)
            pred_records.append(
                {
                    "schema_version": "r70_pred_record_v1",
                    "workstream": "tableA_w_roi_6board",
                    "arm": wc["arm"],
                    "sample_id": sid,
                    "board_id": b["board_id"],
                    "family_id": b["family_id"],
                    "model_key": mk,
                    "model_name": meta["model_name"],
                    "mode": "W",
                    "call_count": 1,
                    "vis_tokens_total": wc["vis_tokens"],
                    "gen_tokens_total": wc["gen_tokens"],
                    "trunc_count": 1 if wc["truncated"] else 0,
                    "eos_hit_count": 1 if wc["eos_hit"] else 0,
                    "gpu_s_total": wc["gpu_s"],
                    "stage_counts": {"raw_global": len(raw_boxes), "midline_owned": len(raw_boxes), "post_nms": len(post_nms)},
                    "predictions": post_nms,
                }
            )

        # 2. s20_front T_768 calibration (qwen3, qwen2)
        if mk in ("qwen3", "qwen2"):
            t_calls = [c for c in m_calls if c["workstream"] == "s20_t768_calibration"]
            assert len(t_calls) == 35
            tile_items = {int(c["tile_index"]): c["parsed"].get("items", []) for c in t_calls}
            rec = reconstruct_board_from_tile_preds(s20_tile_specs, tile_items, iou_thresh=0.50)
            pred_records.append(
                {
                    "schema_version": "r70_pred_record_v1",
                    "workstream": "s20_t768_calibration",
                    "arm": t_calls[0]["arm"],
                    "sample_id": "s20_front",
                    "board_id": "s20",
                    "family_id": s20_info["family_id"],
                    "model_key": mk,
                    "model_name": meta["model_name"],
                    "mode": "T",
                    "call_count": len(t_calls),
                    "vis_tokens_total": sum(int(c["vis_tokens"]) for c in t_calls),
                    "gen_tokens_total": sum(int(c["gen_tokens"]) for c in t_calls),
                    "trunc_count": sum(1 for c in t_calls if c["truncated"]),
                    "eos_hit_count": sum(1 for c in t_calls if c["eos_hit"]),
                    "gpu_s_total": round(sum(float(c["gpu_s"]) for c in t_calls), 3),
                    "stage_counts": rec["counts"],
                    "predictions": rec["post_nms_boxes"],
                }
            )
        else:
            # 3. DeepSeek dense10 prompt probe
            for arm_key in ("deepseek__dense10_1shot_json", "deepseek__dense10_ref_det"):
                p_calls = [c for c in m_calls if c["workstream"] == "deepseek_dense10_prompt_probe" and c["arm"] == arm_key]
                assert len(p_calls) == 10
                subset_specs = [s20_spec_by_idx[int(c["tile_index"])] for c in p_calls]
                tile_items = {int(c["tile_index"]): c["parsed"].get("items", []) for c in p_calls}
                rec = reconstruct_board_from_tile_preds(subset_specs, tile_items, iou_thresh=0.50)
                pred_records.append(
                    {
                        "schema_version": "r70_pred_record_v1",
                        "workstream": "deepseek_dense10_prompt_probe",
                        "arm": arm_key,
                        "sample_id": "s20_front_dense10",
                        "board_id": "s20",
                        "family_id": s20_info["family_id"],
                        "model_key": mk,
                        "model_name": meta["model_name"],
                        "mode": "T_dense10",
                        "tile_indices": [int(c["tile_index"]) for c in p_calls],
                        "call_count": len(p_calls),
                        "vis_tokens_total": sum(int(c["vis_tokens"]) for c in p_calls),
                        "gen_tokens_total": sum(int(c["gen_tokens"]) for c in p_calls),
                        "trunc_count": sum(1 for c in p_calls if c["truncated"]),
                        "eos_hit_count": sum(1 for c in p_calls if c["eos_hit"]),
                        "gpu_s_total": round(sum(float(c["gpu_s"]) for c in p_calls), 3),
                        "stage_counts": rec["counts"],
                        "predictions": rec["post_nms_boxes"],
                    }
                )

    calls_out = R70_ARTIFACTS / "calls.jsonl"
    preds_out = R70_ARTIFACTS / "predictions.jsonl"
    with calls_out.open("w", encoding="utf-8") as f:
        for row in all_calls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with preds_out.open("w", encoding="utf-8") as f:
        for row in pred_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lock_doc = {
        "schema_version": "r70_pre_gt_lock_v1",
        "round": "phase1_round70",
        "gt_read_during_inference": False,
        "gt_read_during_reconstruction": False,
        "total_calls_locked": len(all_calls),
        "total_pred_records_locked": len(pred_records),
        "artifacts": {
            "calls.jsonl": {"path": str(calls_out), "bytes": calls_out.stat().st_size, "sha256": sha256_file(calls_out)},
            "predictions.jsonl": {"path": str(preds_out), "bytes": preds_out.stat().st_size, "sha256": sha256_file(preds_out)},
            "r70_inputs_only.json": {"path": str(inputs_path), "bytes": inputs_path.stat().st_size, "sha256": sha256_file(inputs_path)},
        },
        "raw_worker_sha256": raw_hashes,
    }
    (R70_ARTIFACTS / "pre_gt_lock.json").write_text(json.dumps(lock_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PRE_GT_LOCK_R70_OK calls={len(all_calls)} pred_records={len(pred_records)} preds_sha={lock_doc['artifacts']['predictions.jsonl']['sha256'][:16]}")


if __name__ == "__main__":
    main()
