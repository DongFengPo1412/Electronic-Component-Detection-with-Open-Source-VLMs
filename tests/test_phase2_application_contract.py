"""Application regressions for frozen Phase 2 runs."""
import json

if __package__:
    from .test_round32_scope_validation_and_alignment import _make_base_coco, _setup_service_with_job
else:
    from test_round32_scope_validation_and_alignment import _make_base_coco, _setup_service_with_job


def seed(service, job_id, text, lane, boxes=(), **fields):
    path = service.jobs_dir / job_id / "job_result.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    row = dict(raw_text=text, eos_hit=True, truncated_512=False, dropped_invalid=0,
               parse_status="ok", parsed_items=[], **fields)
    job.update(phase2_path=lane, calls=[row], predictions=list(boxes))
    path.write_text(json.dumps(job), encoding="utf-8")
    return path


def test_numeric_array_is_format_failure_on_readback(tmp_path):
    service, job_id = _setup_service_with_job(str(tmp_path))
    path = seed(service, job_id, "[0, 1000]<|im_end|>", "V", explicit_empty=True)
    original = path.read_bytes()
    result = service.get_job_result(job_id)
    assert result["phase2_assessment"]["response_kind"] == "format_failure"
    assert result["calls"][0]["explicit_empty"] is True
    assert path.read_bytes() == original


def test_g_scoring_retains_unauthorized_predictions(tmp_path):
    service, job_id = _setup_service_with_job(str(tmp_path))
    path = seed(service, job_id, "unsupported response", "G", [
        {"prediction_id": "p1", "label": "resistor", "bbox_xyxy": [100, 100, 140, 120]}
    ])
    job = json.loads(path.read_text(encoding="utf-8"))
    job["phase2_scope"] = {"id": "03", "labels": ["diode"], "region": "unconstrained"}
    path.write_text(json.dumps(job), encoding="utf-8")
    ev = service.evaluate_job_with_coco(job_id=job_id, coco_gt=_make_base_coco())["post_hoc_eval"]
    assert (ev["metrics"]["tp"], ev["metrics"]["fp"], ev["metrics"]["fn"]) == (0, 1, 0)
    assert ev["phase2_scope"]["unauthorized_prediction_ids"] == ["p1"]
    assert not ev["whole_board_f1_valid"]

import pytest

from pcb_vlm.evaluation.phase2_application import assess_receipt


@pytest.mark.parametrize(("text", "changes", "kind"), [
    ("[] <|im_end|>", {}, "explicit_empty"),
    ("[]", {"eos_hit": False}, "format_failure"),
    ("[]", {"truncated_512": True}, "truncated"),
    ("{}", {}, "format_failure"),
    ("[0, 1000]", {}, "format_failure"),
    ("[{}, 1000]", {}, "format_failure"),
    ("```json\n[]\n```", {}, "format_failure"),
    ("[]", {"dropped_invalid": 1}, "format_failure"),
    (None, {}, "unknown"),
])
def test_response_kinds(text, changes, kind):
    row = {"raw_text": text, "eos_hit": True, "parse_status": "ok", **changes}
    assert assess_receipt(row, 0)["response_kind"] == kind


@pytest.mark.parametrize(("coords", "reason"), [
    ([0, 1, 1001, 200], "outside_normalized_frame"),
    ([20, 1, 1, 200], "reversed_or_degenerate"),
    ([1, 1, 1, 1], "reversed_or_degenerate"),
    ([1, 1, float("inf"), 2], "invalid_coordinates"),
])
def test_raw_invalid_items_remain_visible(coords, reason):
    row = {"raw_text": "[{}]", "eos_hit": True, "parse_status": "ok",
           "parsed_items": [{"norm_box": coords}]}
    result = assess_receipt(row, 1)
    assert result["invalid_parsed_items"][0]["reason"] == reason
    assert not result["count_complete"]
