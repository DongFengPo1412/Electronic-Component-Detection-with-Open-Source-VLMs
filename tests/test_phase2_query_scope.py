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


def test_class_normalization_survives_scoring_and_query_export(tmp_path):
    svc, jid = _setup_service_with_job(str(tmp_path))
    path = svc.jobs_dir / jid / "job_result.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    job["roi"] = {"image_path": "unused", "offset_x": 0, "offset_y": 0}
    path.write_text(json.dumps(job), encoding="utf-8")
    gt = _make_base_coco()
    gt["categories"][1]["name"] = " Resistor "
    score = svc.evaluate_job_with_coco(job_id=jid, coco_gt=gt)["post_hoc_eval"]
    assert score["gts"][0]["label"] == "resistor"
    for metrics in score["metrics"]["per_class"].values():
        assert metrics["tp"] + metrics["fn"] == metrics["gt_count"]
        assert metrics["fn"] >= 0
    query = svc.execute_composite_query(job_id=jid, query_text="只找电阻")
    args = dict(job_id=jid, query_id=query["query_id"])
    svc.evaluate_composite_query_posthoc_gt(**args, coco_gt=gt)
    exported = json.loads(svc.export_composite_query_json(**args)[0])["post_hoc_query_eval"]
    for row in (score["metrics"]["per_class"]["resistor"], exported):
        assert (row["gt_count"], row["tp"], row["fp"], row["fn"]) == (1, 1, 1, 0)
        assert row["f1"] == pytest.approx(2 / 3, abs=1e-6)


@pytest.mark.parametrize("on_image", [True, False])
def test_misspelled_scope_does_not_replace_partial_score(tmp_path, on_image):
    svc, jid = _setup_service_with_job(str(tmp_path))
    path = svc.jobs_dir / jid / "job_result.json"
    gt = _make_base_coco()
    svc.evaluate_job_with_coco(job_id=jid, coco_gt=gt)
    saved = path.read_bytes()
    dest = gt["images"][0] if on_image else gt
    dest["evalScope"] = gt.pop("eval_scope")
    dest["evalWindows"] = gt.pop("eval_windows")
    with pytest.raises(DemoError) as error:
        svc.evaluate_job_with_coco(job_id=jid, coco_gt=gt)
    assert error.value.status_code == 400
    assert saved == path.read_bytes()


def test_empty_predictions_have_no_precision_across_reports(tmp_path):
    svc, jid = _setup_service_with_job(str(tmp_path))
    path = svc.jobs_dir / jid / "job_result.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    job.update(predictions=[], kept_predictions_count=0, instruction_spec={"target_class": "resistor"})
    path.write_text(json.dumps(job), encoding="utf-8")
    score = svc.evaluate_job_with_coco(job_id=jid, coco_gt=_make_base_coco())["post_hoc_eval"]
    for key in ("metrics", "single_class_eval", "class_agnostic_eval"):
        assert score[key]["precision"] is None
        assert score[key]["recall"] == 0
        assert score[key]["f1"] == 0


@pytest.mark.parametrize("text", [
    "找出不是电阻的所有元件", "不识别电阻", "do not detect resistors",
    "只要最左边的一个电阻", "find the leftmost resistor", "不要检测左侧电阻",
])
def test_unsupported_intents_are_not_positive_filters(text):
    from pcb_vlm.evaluation.language_instruction import parse_pcb_language_instruction
    from pcb_vlm.evaluation.spatial_experiment import parse_spatial_pcb_instruction

    for parse in (parse_pcb_language_instruction, parse_spatial_pcb_instruction, parse_composite_query):
        assert not parse(text)["ok"]


def test_separate_counts_are_not_a_negative_command():
    spec = parse_composite_query("分别统计电容和电阻")
    assert spec["ok"] and spec["count_requested"]
    assert set(spec["target_classes"]) == {"capacitor", "resistor"}
    assert not parse_composite_query("请别统计电阻")["ok"]
