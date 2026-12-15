"""Unit tests for Round 68 Dual Independent Scorers (repo_r41 vs cleanroom_v1)."""
from __future__ import annotations

import math
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dual_scorers_r68 import (
    cleanroom_is_valid_box,
    cleanroom_match_case,
    repo_r41_match_case,
    score_records_dual,
)


def _both(gt, preds, ignore=(), unauth=(), iou=0.50):
    a = repo_r41_match_case(gt, preds, ignore_regions=ignore, unauthorized_boxes=unauth, iou_thresh=iou)
    b = cleanroom_match_case(gt, preds, ignore_regions=ignore, unauthorized_boxes=unauth, iou_thresh=iou)
    assert (a["tp"], a["fp"], a["fn"]) == (b["tp"], b["fp"], b["fn"]), f"Parity failed: A={a} B={b}"
    assert a["ignored_edge"] == b["ignored_edge"], f"Ignore parity failed: A={a} B={b}"
    return a, b


def test_exact_overlap() -> None:
    gt = [{"id": 1, "label": "resistor", "bbox_xyxy": [10, 20, 50, 40]}]
    preds = [{"label": "resistor", "bbox_xyxy": [10, 20, 50, 40]}]
    a, _ = _both(gt, preds)
    assert (a["tp"], a["fp"], a["fn"]) == (1, 0, 0)


def test_same_box_diff_class() -> None:
    gt = [{"id": 1, "label": "resistor", "bbox_xyxy": [10, 20, 50, 40]}]
    preds = [{"label": "capacitor", "bbox_xyxy": [10, 20, 50, 40]}]
    a, b = _both(gt, preds)
    assert (a["tp"], a["fp"], a["fn"]) == (0, 1, 1)
    assert b["geom_1to1_tp"] == 1  # class-agnostic matches


def test_one_to_many_duplicates() -> None:
    gt = [{"id": 1, "label": "capacitor", "bbox_xyxy": [100, 100, 140, 130]}]
    preds = [
        {"label": "capacitor", "bbox_xyxy": [100, 100, 140, 130], "score": 0.9},
        {"label": "capacitor", "bbox_xyxy": [101, 100, 140, 130], "score": 0.8},
        {"label": "capacitor", "bbox_xyxy": [102, 100, 140, 130], "score": 0.7},
    ]
    a, _ = _both(gt, preds)
    assert (a["tp"], a["fp"], a["fn"]) == (1, 2, 0)


def test_greedy_score_tiebreak_and_best_gt_tiebreak() -> None:
    # Two identical squares as GTs; prediction 0 has higher IoU with GT2, score tiebreak
    gt = [
        {"id": 10, "label": "ic", "bbox_xyxy": [0, 0, 100, 100]},
        {"id": 20, "label": "ic", "bbox_xyxy": [200, 200, 300, 300]},
    ]
    # Identical IoU with GT 10 and GT 20 -> lowest GT index wins
    p_tie = [{"label": "ic", "bbox_xyxy": [0, 0, 100, 100]}]
    _, b_tie = _both([gt[0], {"id": 20, "label": "ic", "bbox_xyxy": [0, 0, 100, 100]}], p_tie)
    assert b_tie["pred_rows"][0]["matched_gt_id"] == 10

    # Competing score sort: higher score claims GT 10 even if lower index
    preds = [
        {"label": "ic", "bbox_xyxy": [10, 0, 110, 100], "score": 0.4},
        {"label": "ic", "bbox_xyxy": [0, 0, 100, 100], "score": 0.9},
    ]
    a, b = _both([gt[0]], preds)
    assert (a["tp"], a["fp"], a["fn"]) == (1, 1, 0)
    matched_idx = [pr["pred_index"] for pr in b["pred_rows"] if pr["match_status"] == "TP"]
    assert matched_idx == [1]


def test_empty_predictions_and_empty_gt() -> None:
    gt = [{"id": 1, "label": "diode", "bbox_xyxy": [10, 10, 30, 30]}]
    a1, _ = _both(gt, [])
    assert (a1["tp"], a1["fp"], a1["fn"]) == (0, 0, 1)

    a2, _ = _both([], [])
    assert (a2["tp"], a2["fp"], a2["fn"]) == (0, 0, 0)

    a3, _ = _both([], [{"label": "diode", "bbox_xyxy": [10, 10, 30, 30]}])
    assert (a3["tp"], a3["fp"], a3["fn"]) == (0, 1, 0)


def test_boundary_iou_exact_050_vs_04999() -> None:
    # GT [0, 0, 10, 10] area=100; Pred [0, 0, 20, 10] inter=100, union=200 -> IoU=0.50
    gt = [{"id": 1, "label": "inductor", "bbox_xyxy": [0, 0, 10, 10]}]
    a_hit, _ = _both(gt, [{"label": "inductor", "bbox_xyxy": [0, 0, 20, 10]}])
    assert (a_hit["tp"], a_hit["fp"], a_hit["fn"]) == (1, 0, 0)

    # Pred [0, 0, 20.005, 10] -> IoU = 100 / 200.05 < 0.50
    a_miss, _ = _both(gt, [{"label": "inductor", "bbox_xyxy": [0, 0, 20.005, 10]}])
    assert (a_miss["tp"], a_miss["fp"], a_miss["fn"]) == (0, 1, 1)


def test_ignore_zone_and_unauthorized_and_invalid_boxes() -> None:
    gt = [{"id": 1, "label": "transistor", "bbox_xyxy": [50, 50, 90, 90]}]
    ignore = [[0, 0, 30, 30]]
    preds = [
        {"label": "transistor", "bbox_xyxy": [50, 50, 90, 90]},
        {"label": "resistor", "bbox_xyxy": [0, 0, 30, 30]},  # overlaps ignore region
        {"label": "resistor", "bbox_xyxy": [200, 200, 220, 220]},  # real FP
    ]
    unauth = [{"label": "diode", "bbox_xyxy": [10, 10, 20, 20]}]
    a, b = _both(gt, preds, ignore=ignore, unauth=unauth)
    assert (a["tp"], a["fp"], a["fn"], a["ignored_edge"]) == (1, 2, 0, 1)

    # Invalid boxes: NaN, degenerate, negative, OOB
    assert cleanroom_is_valid_box([0, 0, 10, 10], img_w=768, img_h=768) is True
    assert cleanroom_is_valid_box([0, 0, 0, 10], img_w=768, img_h=768) is False
    assert cleanroom_is_valid_box([-1, 0, 10, 10], img_w=768, img_h=768) is False
    assert cleanroom_is_valid_box([0, 0, float("nan"), 10], img_w=768, img_h=768) is False
    assert cleanroom_is_valid_box([0, 0, 770, 10], img_w=768, img_h=768) is False

    res_inv = cleanroom_match_case(
        gt,
        [
            {"label": "transistor", "bbox_xyxy": [50, 50, 90, 90]},
            {"label": "resistor", "bbox_xyxy": [10, 10, 10, 20]},  # degenerate
            {"label": "resistor", "bbox_xyxy": [-5, 10, 20, 20]},  # negative
            {"label": "resistor", "bbox_xyxy": [700, 10, 800, 20]},  # OOB
        ],
        img_w=768,
        img_h=768,
    )
    assert (res_inv["tp"], res_inv["fp"], res_inv["fn"], res_inv["invalid_boxes"]) == (1, 3, 0, 3)


def test_cross_image_isolation_and_macro_gt0() -> None:
    gt_map = {
        "img_a": {
            "width": 768, "height": 768,
            "boxes": [{"id": 1, "label": "capacitor", "bbox_xyxy": [10, 10, 40, 40]}],
            "ignore": [],
        },
        "img_b": {
            "width": 768, "height": 768,
            "boxes": [{"id": 2, "label": "resistor", "bbox_xyxy": [100, 100, 160, 130]}],
            "ignore": [],
        },
    }
    rows = [
        {
            "case_id": "img_a", "query_kind": "six_class",
            # Cross-image hallucinated box matching img_b's GT -> FP on img_a, FN on img_b
            "predictions_in_scope": [{"label": "resistor", "bbox_xyxy": [100, 100, 160, 130]}],
            "unauthorized_boxes": [], "truncated": True, "duplicate_count": 0,
        },
        {
            "case_id": "img_b", "query_kind": "six_class",
            "predictions_in_scope": [],
            "unauthorized_boxes": [], "truncated": False, "duplicate_count": 0,
        },
    ]
    res = score_records_dual(rows, gt_map, enforce_img_bounds=True)
    assert res["dual_match_exact"] is True
    assert res["engine_b_cleanroom"]["tp"] == 0
    assert res["engine_b_cleanroom"]["fp"] == 1
    assert res["engine_b_cleanroom"]["fn"] == 2
    assert res["macro_active_classes"] == 2
    assert res["macro_f1"] == 0.0
    assert res["truncated"] == 1
    assert res["wrong_empty"] == 1


def main() -> None:
    test_exact_overlap()
    test_same_box_diff_class()
    test_one_to_many_duplicates()
    test_greedy_score_tiebreak_and_best_gt_tiebreak()
    test_empty_predictions_and_empty_gt()
    test_boundary_iou_exact_050_vs_04999()
    test_ignore_zone_and_unauthorized_and_invalid_boxes()
    test_cross_image_isolation_and_macro_gt0()
    print("DUAL_SCORER_UNIT_TESTS_OK (8/8 suites passed)")


if __name__ == "__main__":
    main()
