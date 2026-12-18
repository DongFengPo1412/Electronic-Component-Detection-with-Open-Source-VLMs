"""Application interpretation of frozen worker receipts and query constraints."""

import json
import math


_EOS_SUFFIXES = ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>")


def assess_receipt(row, prediction_count):
    """Preserve worker fields and classify the response for application consumers."""
    raw = row.get("raw_text", row.get("raw_output"))
    items = row.get("parsed_items") or []
    invalid = []
    for index, item in enumerate(items):
        box = item.get("norm_box")
        reason = None
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(
            type(value) in (int, float) and math.isfinite(value) for value in box
        ):
            reason = "invalid_coordinates"
        else:
            x1, y1, x2, y2 = box
            if x1 >= x2 or y1 >= y2:
                reason = "reversed_or_degenerate"
            elif min(box) < 0 or max(box) > 1000:
                reason = "outside_normalized_frame"
        if reason:
            invalid.append({"item_index": index, "reason": reason, "norm_box": box})

    response_kind = "unknown"
    if isinstance(raw, str):
        cleaned = raw.strip()
        for suffix in _EOS_SUFFIXES:
            cleaned = cleaned.removesuffix(suffix).strip()
        try:
            decoded = json.loads(cleaned)
        except ValueError:
            decoded = None  # Qwen native structured output need not be JSON.
        mixed_array = isinstance(decoded, list) and any(not isinstance(item, dict) for item in decoded)
        usable = not row.get("dropped_invalid") and not invalid and bool(row.get("eos_hit"))
        if row.get("truncated_512"):
            response_kind = "truncated"
        elif cleaned == "[]" and usable and not items and not prediction_count:
            response_kind = "explicit_empty"
        elif (usable and prediction_count and prediction_count == len(items)
              and cleaned and not mixed_array and row.get("parse_status") == "ok"):
            response_kind = "complete_nonempty"
        else:
            response_kind = "format_failure"

    return {
        "version": 1,
        "response_kind": response_kind,
        "count_complete": response_kind in ("explicit_empty", "complete_nonempty"),
        "worker_dropped_invalid": row.get("dropped_invalid"),
        "invalid_parsed_items": invalid,
        "parsed_items_not_retained": max(0, len(items) - prediction_count),
    }


def apply_assessment(result):
    """Derive compatible presentation fields without editing the raw receipt."""
    if result.get("phase2_path") not in ("V", "G"):
        return result
    calls = result.get("calls") or []
    assessment = assess_receipt(calls[0] if len(calls) == 1 else {}, len(result["predictions"]))
    result["phase2_assessment"] = assessment
    kind = assessment["response_kind"]
    termination = dict(result.get("termination_v2") or {})
    termination.update(
        strict_schema_ok=int(assessment["count_complete"]),
        explicit_empty=int(kind == "explicit_empty"),
        syntax_or_format_incomplete_after_eos=int(kind == "format_failure"),
    )
    result["termination_v2"] = termination
    if kind in ("format_failure", "unknown"):
        outcome = dict(result.get("outcome") or {})
        outcome.update(
            outcome_code="parse_failed" if kind == "format_failure" else "unknown",
            outcome_label="输出格式不合规" if kind == "format_failure" else "原始回执不足",
            zero_box_reason="format_non_compliant_zero_valid_boxes"
            if kind == "format_failure" and not result["predictions"] else None,
        )
        result["outcome"] = outcome
    return result
