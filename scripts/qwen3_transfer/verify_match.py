from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import math
from typing import Any, Hashable, Iterable, Mapping, Sequence

Box = tuple[Fraction, Fraction, Fraction, Fraction]
ParsedRecord = tuple[Hashable, Hashable, Box]  # (id, label, bbox)


def _to_exact(value: Any, name: str, item_id: Hashable) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        raise TypeError(
            f"{name} for id={item_id!r} must be a finite real number, got {type(value).__name__}"
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} for id={item_id!r} must be finite, got {value!r}")
        return Fraction(str(value))
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{name} for id={item_id!r} must be finite, got {value!r}")
        return Fraction(value)
    return Fraction(value)


def _parse_records(
    records: Iterable[Mapping[str, Any]],
    source_name: str,
) -> list[ParsedRecord]:
    parsed: list[ParsedRecord] = []
    seen_ids: set[Hashable] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"{source_name}[{idx}] must be a mapping, got {type(rec).__name__}")
        for key in ("id", "label", "bbox"):
            if key not in rec:
                raise KeyError(f"{source_name}[{idx}] missing required field {key!r}")

        item_id = rec["id"]
        if item_id in seen_ids:
            raise ValueError(f"Duplicate id {item_id!r} found in {source_name}")
        seen_ids.add(item_id)

        label = rec["label"]
        raw_bbox = rec["bbox"]
        if (
            not isinstance(raw_bbox, Sequence)
            or isinstance(raw_bbox, (str, bytes, bytearray))
            or len(raw_bbox) != 4
        ):
            raise ValueError(
                f"{source_name}[{idx}] (id={item_id!r}) bbox must be a 4-element xyxy sequence"
            )

        x1 = _to_exact(raw_bbox[0], "bbox[0](x1)", item_id)
        y1 = _to_exact(raw_bbox[1], "bbox[1](y1)", item_id)
        x2 = _to_exact(raw_bbox[2], "bbox[2](x2)", item_id)
        y2 = _to_exact(raw_bbox[3], "bbox[3](y2)", item_id)
        if x2 < x1 or y2 < y1:
            raise ValueError(
                f"{source_name}[{idx}] (id={item_id!r}) invalid xyxy bbox: {tuple(raw_bbox)!r}"
            )

        parsed.append((item_id, label, (x1, y1, x2, y2)))

    return parsed


def iou_xyxy(box_a: Box, box_b: Box) -> Fraction:
    """Exact continuous xyxy IoU."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    if ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1:
        return Fraction(0)

    ix1 = ax1 if ax1 > bx1 else bx1
    iy1 = ay1 if ay1 > by1 else by1
    ix2 = ax2 if ax2 < bx2 else bx2
    iy2 = ay2 if ay2 < by2 else by2

    inter = (ix2 - ix1) * (iy2 - iy1)
    if inter <= 0:
        return Fraction(0)

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return Fraction(0)
    return inter / union


def _match_parsed(
    preds: Sequence[ParsedRecord],
    gts: Sequence[ParsedRecord],
    iou_threshold: Fraction,
) -> list[tuple[Hashable, Hashable]]:
    if not (Fraction(0) < iou_threshold <= Fraction(1)):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")

    # 按真值文件原顺序分桶，保持每类内部严格文件顺序
    gts_by_label: dict[Hashable, list[tuple[int, Hashable, Box]]] = defaultdict(list)
    for gt_idx, (gt_id, gt_label, gt_box) in enumerate(gts):
        gts_by_label[gt_label].append((gt_idx, gt_id, gt_box))

    used_gt_indices: set[int] = set()
    matched_pairs: list[tuple[Hashable, Hashable]] = []

    # 严格按预测原输出顺序遍历
    for pred_id, pred_label, pred_box in preds:
        candidates = gts_by_label.get(pred_label)
        if not candidates:
            continue

        best_gt_idx: int | None = None
        best_gt_id: Hashable = None
        best_iou: Fraction | None = None

        for gt_idx, gt_id, gt_box in candidates:
            if gt_idx in used_gt_indices:
                continue
            iou = iou_xyxy(pred_box, gt_box)
            if iou < iou_threshold:
                continue
            # 仅严格大于时替换，保证平局取文件顺序先来者
            if best_iou is None or iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
                best_gt_id = gt_id

        if best_gt_idx is not None:
            used_gt_indices.add(best_gt_idx)
            matched_pairs.append((pred_id, best_gt_id))

    return matched_pairs


def match_ids_at_threshold(
    predictions: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    iou_threshold: float | Decimal | Fraction,
) -> list[tuple[Hashable, Hashable]]:
    """单门槛复核：返回按预测输出顺序排列的命中 (pred_id, gt_id) 列表。"""
    preds = _parse_records(predictions, "predictions")
    gts = _parse_records(ground_truths, "ground_truths")
    thresh = _to_exact(iou_threshold, "iou_threshold", "threshold")
    return _match_parsed(preds, gts, thresh)


def verify_matches(
    predictions: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    thresholds: Sequence[float] = (0.5, 0.75),
) -> dict[float, list[tuple[Hashable, Hashable]]]:
    """独立在各门槛（默认 0.5 与 0.75）下复核，返回 {threshold: [(pred_id, gt_id), ...]}。"""
    preds = _parse_records(predictions, "predictions")
    gts = _parse_records(ground_truths, "ground_truths")
    return {
        t: _match_parsed(preds, gts, _to_exact(t, "iou_threshold", t))
        for t in thresholds
    }


if __name__ == "__main__":
    sample_gts = [
        {"id": "g1", "label": "R", "bbox": [0, 0, 10, 10]},
        {"id": "g2", "label": "R", "bbox": [0, 0, 10, 10]},   # 与 g1 同框，测试平局先来
        {"id": "g3", "label": "C", "bbox": [20, 0, 30, 10]},
        {"id": "g4", "label": "R", "bbox": [40, 0, 50, 10]},
        {"id": "g5", "label": "C", "bbox": [60, 0, 70, 10]},
        {"id": "g6", "label": "C", "bbox": [62, 0, 72, 10]},  # 与 g5 重叠但 IoU 更高
    ]
    sample_preds = [
        {"id": "p1", "label": "R", "bbox": [0, 0, 10, 6]},    # IoU=0.60：0.5占g1，0.75不命中
        {"id": "p2", "label": "R", "bbox": [0, 0, 10, 8]},    # IoU=0.80：0.5占g2，0.75占g1
        {"id": "p3", "label": "R", "bbox": [20, 0, 30, 10]},  # 异类，不匹配 g3
        {"id": "p4", "label": "C", "bbox": [20, 0, 30, 7.5]}, # 精确 IoU=0.75
        {"id": "p5", "label": "R", "bbox": [40, 0, 50, 5]},   # 精确 IoU=0.50
        {"id": "p6", "label": "C", "bbox": [62, 0, 72, 10]},  # 对 g5 为 2/3、对 g6 为 1.0 -> 选 g6
    ]

    result = verify_matches(sample_preds, sample_gts)
    assert result[0.5] == [
        ("p1", "g1"),
        ("p2", "g2"),
        ("p4", "g3"),
        ("p5", "g4"),
        ("p6", "g6"),
    ]
    assert result[0.75] == [
        ("p2", "g1"),
        ("p4", "g3"),
        ("p6", "g6"),
    ]
    print("IoU>=0.50:", result[0.5])
    print("IoU>=0.75:", result[0.75])
