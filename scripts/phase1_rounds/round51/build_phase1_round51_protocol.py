"""Phase 1 Round 51 Protocol & Union8 Candidate Pool Builder (Zero GT Read)."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter
from typing import Any, Dict, List, Tuple

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
for _p in (R12_SCRIPTS, R37_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase1_round12_protocol import sha256_file, write_json  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R43_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round43-20261129\raw")
R44_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round44-20261129\raw")
R45_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round45-20261129\raw")
R46_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round46-20261129\raw")
R50_RAW = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\raw")
R50_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round50-20261129\phase1_round50_frozen_protocol.json")

CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round51-20261129")
ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round51-20261129")

SUITES = ("fics_dev6", "nat6", "fpic_extra6", "phone2")
VIEW_ORDER = ("q_r22", "q_r27", "q_r43A", "g_r22", "g_r27", "g_r43A", "g_r46A", "g_r46B")
CLUSTER_IOU = 0.50


def _stage1_path(view: str, suite: str) -> pathlib.Path:
    if view == "q_r22":
        return R45_RAW / f"stage1_qwen3_r45_r22_unm_quad448_{suite}.jsonl"
    if view == "q_r27":
        return R45_RAW / f"stage1_qwen3_r45_r27_unm_quad448_{suite}.jsonl"
    if view == "q_r43A":
        return R45_RAW / f"stage1_qwen3_r45_r43A_unm_quad448_{suite}.jsonl"
    if view == "g_r22":
        if suite in ("fics_dev6", "nat6"):
            return R43_RAW / f"stage1_qwen3_r43_r22_tok768_fc85_{suite}.jsonl"
        return R44_RAW / f"stage1_qwen3_r44_r22_tok768_fc85_{suite}.jsonl"
    if view == "g_r27":
        if suite in ("fics_dev6", "nat6"):
            return R43_RAW / f"stage1_qwen3_r43_r27_tok768_fc85_{suite}.jsonl"
        return R44_RAW / f"stage1_qwen3_r44_r27_tok768_fc85_{suite}.jsonl"
    if view == "g_r43A":
        if suite in ("fics_dev6", "nat6"):
            return R43_RAW / f"stage1_qwen3_r43_armA_tok768_fc85_{suite}.jsonl"
        return R44_RAW / f"stage1_qwen3_r44_r43A_tok768_fc85_{suite}.jsonl"
    if view == "g_r46A":
        return R46_RAW / f"stage1_qwen3_r46_r46A_tok768_fc85_{suite}.jsonl"
    if view == "g_r46B":
        return R46_RAW / f"stage1_qwen3_r46_r46B_tok768_fc85_{suite}.jsonl"
    raise ValueError(f"Unknown view: {view}")


def _box_key(suite: str, case_id: str, bb: List[float]) -> str:
    return f"{suite}|{case_id}|{bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f},{bb[3]:.2f}"


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    stage1_sources: Dict[str, Dict[str, str]] = {}
    for suite in SUITES:
        for view in VIEW_ORDER:
            p = _stage1_path(view, suite)
            assert p.exists(), f"Missing Stage-1 source: {p}"
            stage1_sources[f"{view}_{suite}"] = {"path": str(p), "sha256": sha256_file(p)}

    template_files: Dict[str, Dict[str, str]] = {}
    for suite in SUITES:
        tp = R45_RAW / f"stage1_qwen3_r45_ms6_ce_cons2_{suite}.jsonl"
        assert tp.exists(), f"Missing template file: {tp}"
        template_files[suite] = {"path": str(tp), "sha256": sha256_file(tp)}

    r50_proto = json.loads(R50_PROTO.read_text(encoding="utf-8"))
    r49_verifiers: Dict[str, Dict[str, str]] = {}
    for arm_name, info in r50_proto["r49_verifiers"].items():
        wp = pathlib.Path(info["weights_file"])
        assert wp.exists(), f"Missing R49 verifier weights: {wp}"
        actual_sha = sha256_file(wp)
        assert actual_sha == info["weights_sha256"], f"R49 verifier SHA mismatch: {arm_name}"
        r49_verifiers[arm_name] = {
            "dir": info["dir"],
            "weights_file": info["weights_file"],
            "weights_sha256": actual_sha,
        }

    r50_refiners: Dict[str, Dict[str, str]] = {}
    for arm_name in ("armA_r50_refiner_vis_s50", "armB_r50_refiner_vis_s51"):
        rec_p = R50_RAW / f"stage1_qwen3_r50_{arm_name}_train_receipt.json"
        assert rec_p.exists(), f"Missing R50 train receipt: {rec_p}"
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        ckpt = rec["saved_checkpoints"]["step_375"]
        wp = pathlib.Path(ckpt["weights_file"])
        assert wp.exists(), f"Missing R50 refiner weights: {wp}"
        actual_sha = sha256_file(wp)
        assert actual_sha == ckpt["weights_sha256"], f"R50 refiner SHA mismatch: {arm_name}"
        r50_refiners[arm_name] = {
            "dir": ckpt["dir"],
            "weights_file": ckpt["weights_file"],
            "weights_sha256": actual_sha,
        }

    # Build class-agnostic union8 clusters per (suite, case_id)
    candidates: List[Dict[str, Any]] = []
    suite_counts: Dict[str, int] = {}

    for suite in SUITES:
        case_order: List[str] = []
        by_case_view: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

        for view in VIEW_ORDER:
            p = pathlib.Path(stage1_sources[f"{view}_{suite}"]["path"])
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row["task"] != "six_class":
                    continue
                cid = row["case_id"]
                if cid not in case_order:
                    case_order.append(cid)
                preds = sorted(
                    row["predictions_in_scope"],
                    key=lambda b: tuple(float(v) for v in b["bbox_xyxy"]),
                )
                by_case_view[(cid, view)] = preds

        s_cnt = 0
        for cid in case_order:
            clusters: List[Dict[str, Any]] = []
            for view in VIEW_ORDER:
                for b in by_case_view.get((cid, view), []):
                    bb = [float(v) for v in b["bbox_xyxy"]]
                    lbl = str(b["label"])
                    best_idx = -1
                    best_iou = 0.0
                    for idx, cl in enumerate(clusters):
                        if view in cl["views"]:
                            continue
                        iv = _iou(bb, cl["mean_bbox"])
                        if iv >= CLUSTER_IOU and iv > best_iou:
                            best_iou = iv
                            best_idx = idx
                    if best_idx >= 0:
                        cl = clusters[best_idx]
                        cl["boxes"].append(bb)
                        cl["labels"].append(lbl)
                        cl["views"].add(view)
                        n = float(len(cl["boxes"]))
                        cl["mean_bbox"] = [
                            sum(x[j] for x in cl["boxes"]) / n for j in range(4)
                        ]
                    else:
                        clusters.append({
                            "boxes": [bb],
                            "labels": [lbl],
                            "views": {view},
                            "mean_bbox": list(bb),
                        })

            for cl in clusters:
                mb = [round(float(v), 2) for v in cl["mean_bbox"]]
                views_sorted = sorted(cl["views"])
                q_votes = sum(1 for v in views_sorted if v.startswith("q_"))
                g_votes = sum(1 for v in views_sorted if v.startswith("g_"))
                maj_lbl = Counter(cl["labels"]).most_common(1)[0][0]
                key = _box_key(suite, cid, mb)
                candidates.append({
                    "key": key,
                    "suite": suite,
                    "case_id": cid,
                    "bbox_xyxy": mb,
                    "votes": len(views_sorted),
                    "quad_votes": q_votes,
                    "glob_votes": g_votes,
                    "majority_label": maj_lbl,
                    "views": views_sorted,
                })
                s_cnt += 1
        suite_counts[suite] = s_cnt

    cand_path = CACHE_DIR / "r51_union8_candidates.json"
    write_json(cand_path, {
        "schema_version": "r51_union8_candidates_v1",
        "cluster_iou": CLUSTER_IOU,
        "total_candidates": len(candidates),
        "suite_counts": suite_counts,
        "candidates": candidates,
    })

    proto = {
        "schema_version": "phase1_round51_frozen_protocol_v1",
        "unmerged_peft": True,
        "gt_read_during_build": False,
        "cluster_iou": CLUSTER_IOU,
        "view_order": list(VIEW_ORDER),
        "crop_params": {"out_size": 256, "context_scale": 2.5, "min_crop_side": 96.0},
        "nms_params": {"same_iou": 0.45, "cross_iou": 0.65, "ref_agree_iou": 0.30, "p2_shift_iou": 0.78},
        "candidates_file": str(cand_path),
        "candidates_sha256": sha256_file(cand_path),
        "total_candidates": len(candidates),
        "suite_counts": suite_counts,
        "stage1_sources": stage1_sources,
        "template_files": template_files,
        "r49_verifiers": r49_verifiers,
        "r50_refiners": r50_refiners,
    }
    proto_path = ART_DIR / "phase1_round51_frozen_protocol.json"
    write_json(proto_path, proto)
    print(f"R51_PROTOCOL_OK total_candidates={len(candidates)} suite_counts={suite_counts}", flush=True)


if __name__ == "__main__":
    main()
