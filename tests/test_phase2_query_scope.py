import json
from unittest.mock import patch

import pytest

if __package__:
    from .test_round32_scope_validation_and_alignment import _make_base_coco, _setup_service_with_job
else:
    from test_round32_scope_validation_and_alignment import _make_base_coco, _setup_service_with_job

from pcb_vlm.evaluation.composite_detector import parse_composite_query
from pcb_vlm.evaluation.final_demo_service import DemoError


@pytest.mark.parametrize("include_outside, other_class", [(False, False), (True, False), (True, True)])
def test_query_score_uses_only_annotated_windows(tmp_path, include_outside, other_class):
    service, job_id = _setup_service_with_job(str(tmp_path))
    result_path = service.jobs_dir / job_id / "job_result.json"
    original = result_path.read_bytes()
    q = {
        "query_spec": {"target_classes": ["resistor"], "region_mode": "left_half"},
        "orig_wh": [1000, 1000],
        "predictions": [
            {"label": "resistor", "bbox_xyxy": [100, 100, 140, 120]},
            {"label": "resistor", "bbox_xyxy": [100, 800, 140, 820]},
        ],
    }
    if not include_outside:
        q["predictions"].pop()
    if other_class:
        q["predictions"].append({"label": "capacitor", "bbox_xyxy": [140, 100, 160, 120]})
    query_dir = result_path.parent / "composite_queries"
    query_dir.mkdir()
    with patch.object(service, "get_composite_query", return_value=q):
        scored = service.evaluate_composite_query_posthoc_gt(
            job_id=job_id, query_id="query_test", coco_gt=_make_base_coco()
        )
    assert scored["post_hoc_query_eval"]["pred_count"] == 1
    assert scored["post_hoc_query_eval"]["gt_count"] == 1
    assert scored["post_hoc_query_eval"]["outside_eval_windows"] == int(include_outside)
    assert scored["post_hoc_query_eval"]["unscored_query_predictions"] == int(include_outside) + int(other_class)
    assert result_path.read_bytes() == original
    assert len(scored["predictions"]) == 1 + int(include_outside) + int(other_class)


def test_partial_windows_disallow_cross_window_matching(tmp_path):
    service, job_id = _setup_service_with_job(str(tmp_path))
    coco = _make_base_coco()
    coco["annotations"] = [dict(coco["annotations"][0], bbox=[452, 100, 100, 20])]
    path = service.jobs_dir / job_id / "job_result.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    job["predictions"] = [{"label": "resistor", "bbox_xyxy": [448, 100, 548, 120]}]
    path.write_text(json.dumps(job), encoding="utf-8")
    scores = service.evaluate_job_with_coco(job_id=job_id, coco_gt=coco)["post_hoc_eval"]["metrics"]
    assert (scores["tp"], scores["fp"], scores["fn"]) == (0, 1, 1)


@pytest.mark.parametrize("query", ["除电阻外的所有器件都找出来并计数", "所有器件但不要电阻"])
def test_exclusion_of_known_class(query):
    result = parse_composite_query(query)
    assert result["ok"]
    assert set(result["target_classes"]) == {"capacitor", "inductor", "diode", "transistor", "ic"}


@pytest.mark.parametrize("query", ["所有器件但不要芯片座", "只找电阻但不要电阻", "左半边右半边电阻"])
def test_unclear_or_conflicting_query(query):
    assert not parse_composite_query(query)["ok"]


def test_invalid_ground_truth_is_rejected(tmp_path):
    service, job_id = _setup_service_with_job(str(tmp_path))
    coco = _make_base_coco()
    coco["annotations"][0]["bbox"][2] = float("inf")
    with pytest.raises(DemoError):
        service.evaluate_job_with_coco(job_id=job_id, coco_gt=coco)

def test_standalone_score_survives_read_and_export_until_parent_remaps(tmp_path):
    service, job = _setup_service_with_job(str(tmp_path))
    result = service.jobs_dir / job / "job_result.json"
    raw = json.loads(result.read_text(encoding="utf-8"))
    raw["roi"] = {"image_path": "unused", "offset_x": 0, "offset_y": 0}
    result.write_text(json.dumps(raw), encoding="utf-8")
    original = result.read_bytes()
    query = service.execute_composite_query(job_id=job, query_text="找出左半边所有电阻")
    args = dict(job_id=job, query_id=query["query_id"])
    coco = _make_base_coco()
    coco["images"][0].pop("sha256")
    coco["images"].append(dict(id=2, file_name="other.png", width=1000, height=1000))
    coco["annotations"].append(dict(coco["annotations"][1], image_id=2, id=99))
    service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco, target_image_id=1)
    assert result.read_bytes() == original
    assert service.get_composite_query(**args)["gt_loaded"]
    export = lambda: json.loads(service.export_composite_query_json(**args)[0])
    assert export()["post_hoc_query_eval"]["tp"] == 1
    service.evaluate_job_with_coco(job_id=job, coco_gt=coco, target_image_id=1)
    assert service.get_latest_composite_query(job_id=job)["gt_loaded"]
    remap = dict(coco_gt=coco, target_image_id=2, confirm_manual_mapping=True)
    service.evaluate_job_with_coco(job_id=job, **remap)
    stale = export()
    assert not stale["gt_loaded"]
    for key in ("post_hoc_query_eval", "predictions_matched", "scoped_gts"):
        assert key not in stale and "legacy_" + key in stale
    with pytest.raises(DemoError):
        service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco, target_image_id=1)
    service.evaluate_composite_query_posthoc_gt(**args, **remap)
    fresh = export()["post_hoc_query_eval"]
    assert (fresh["coco_image_id"], fresh["tp"], fresh["fp"]) == (2, 0, 1)
    coco["annotations"].pop()
    service.evaluate_job_with_coco(job_id=job, **remap)
    assert not export()["gt_loaded"]


def test_manual_mapping_requires_explicit_boolean():
    from scripts.fics_final_demo import _mapping_options
    for payload in ({"confirm_manual_mapping": "false"}, {"target_image_id": 1.5},
                    {"target_image_id": True}):
        with pytest.raises(DemoError):
            _mapping_options(payload)
    assert _mapping_options({"target_image_id": "0"})["target_image_id"] == 0
