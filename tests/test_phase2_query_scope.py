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


@pytest.mark.parametrize("uploaded,reference,board_id", [
    ("board.png", "board.jpeg", "different"),
    ("board.png", "unrelated.png", "board"),
    ("board_upload.png", "board_upload.png", "board_upload"),
    ("upload.png", "upload.png", "upload"),
])
def test_weak_names_require_confirmation_and_preserve_scores(tmp_path, uploaded, reference, board_id):
    service, job = _setup_service_with_job(str(tmp_path))
    result = service.jobs_dir / job / "job_result.json"
    raw = json.loads(result.read_text(encoding="utf-8"))
    raw.update(safe_filename=uploaded, roi=dict(image_path="unused", offset_x=0, offset_y=0))
    result.write_text(json.dumps(raw), encoding="utf-8")
    coco = _make_base_coco()
    # Even renamed or generic filenames remain valid with matching hashes.
    initial = service.evaluate_job_with_coco(job_id=job, coco_gt=coco)
    assert initial["post_hoc_eval"]["image_identity_verified"]
    q = service.execute_composite_query(job_id=job, query_text="找出左半边所有电阻")
    args = dict(job_id=job, query_id=q["query_id"])
    service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco)
    query = result.parent / "composite_queries" / (q["query_id"] + ".json")
    before = result.read_bytes(), query.read_bytes()
    image = coco["images"][0]
    image.pop("sha256")
    image.update(file_name=reference, board_id=board_id)
    for confirm in (False, "false"):
        with pytest.raises(DemoError):
            service.evaluate_job_with_coco(job_id=job, coco_gt=coco, target_image_id=1,
                                           confirm_manual_mapping=confirm)
    with pytest.raises(DemoError, match="缺少身份对应依据"):
        service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco)
    assert (result.read_bytes(), query.read_bytes()) == before
    accepted = service.evaluate_job_with_coco(job_id=job, coco_gt=coco, confirm_manual_mapping=True)
    assert accepted["post_hoc_eval"]["identity_basis"] == "manual_user_confirmation"
    assert not accepted["post_hoc_eval"]["image_identity_verified"]


def test_unique_full_filename_wins_over_stem_or_board_id(tmp_path):
    service, job = _setup_service_with_job(str(tmp_path))
    coco = _make_base_coco()
    coco["images"][0].pop("sha256")
    coco["images"][0].update(file_name="images/board.png", board_id="board-png")
    coco["images"].append(dict(id=2, file_name="board.jpeg", board_id="board",
                               width=1000, height=1000))
    result = service.evaluate_job_with_coco(job_id=job, coco_gt=coco)
    assert result["post_hoc_eval"]["coco_image_id"] == 1
    assert result["post_hoc_eval"]["identity_basis"] == "filename_and_dimensions_only"


@pytest.mark.parametrize("variant", ["legacy", "duplicate", "other_hash"])
def test_explicit_id_is_not_proof_of_identity(tmp_path, variant):
    service, job = _setup_service_with_job(str(tmp_path))
    result = service.jobs_dir / job / "job_result.json"
    coco = _make_base_coco()
    image = coco["images"][0]
    sha = image.pop("sha256")
    if variant == "legacy":
        raw = json.loads(result.read_text(encoding="utf-8"))
        raw.pop("filename_normalized")
        result.write_text(json.dumps(raw), encoding="utf-8")
    else:
        image.update(board_id="A", file_name="a/board.png")
        other = dict(id=2, file_name="b/board.png", board_id="B", width=1000, height=1000)
        if variant == "other_hash":
            other.update(file_name="renamed.png", sha256=sha)
            coco["annotations"].append(dict(coco["annotations"][0], id=91, image_id=2))
        coco["images"].append(other)
    original = result.read_bytes()
    with pytest.raises(DemoError, match="缺少身份对应依据"):
        service.evaluate_job_with_coco(job_id=job, coco_gt=coco, target_image_id=1)
    assert result.read_bytes() == original
    if variant == "other_hash":
        assert service.evaluate_job_with_coco(job_id=job, coco_gt=coco)["post_hoc_eval"]["coco_image_id"] == 2
    manual = service.evaluate_job_with_coco(job_id=job, coco_gt=coco, target_image_id=1,
                                            confirm_manual_mapping=True)
    assert manual["post_hoc_eval"]["identity_basis"] == "manual_user_confirmation"


def test_manual_mapping_requires_explicit_boolean():
    from scripts.fics_final_demo import _mapping_options
    for payload in ({"confirm_manual_mapping": "false"}, {"target_image_id": 1.5},
                    {"target_image_id": True}):
        with pytest.raises(DemoError):
            _mapping_options(payload)
    assert _mapping_options({"target_image_id": "0"})["target_image_id"] == 0


@pytest.mark.parametrize("label", [" Resistor ", "RESISTOR"])
def test_query_counts_and_score_normalize_prediction_labels(tmp_path, label):
    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    raw["roi"] = {"offset_x": 0, "offset_y": 0}
    raw["predictions"][0]["label"] = label
    path.write_text(json.dumps(raw), encoding="utf8")
    original = path.read_bytes()
    query = service.execute_composite_query(job_id=job, query_text="找左半边的电阻")
    assert query["predicted_count"] == query["class_counts"]["resistor"] == 2
    args = dict(job_id=job, query_id=query["query_id"])
    coco = _make_base_coco()
    coco.pop("eval_scope")
    coco.pop("eval_windows")
    # Emulate an older query with a noncanonical label and an undercount.
    file = path.parent / "composite_queries" / (query["query_id"] + ".json")
    query["predictions"][0]["label"] = label
    query["class_counts"]["resistor"] = 1
    query["post_hoc_query_eval"] = {"pred_count": 1, "f1": 0.0}
    query["gt_loaded"] = True
    file.write_text(json.dumps(query), encoding="utf8")
    before = file.read_bytes()
    older = service.get_composite_query(**args)
    assert not older["gt_loaded"] and "post_hoc_query_eval" not in older
    assert older["legacy_post_hoc_query_eval"] == query["post_hoc_query_eval"]
    assert file.read_bytes() == before
    scored = service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco)
    score = scored["post_hoc_query_eval"]
    assert (score["pred_count"], score["tp"], score["fp"], score["fn"]) == (2, 1, 1, 0)
    assert score["f1"] == pytest.approx(2 / 3, abs=1e-6)
    exported = json.loads(service.export_composite_query_json(**args)[0])
    assert exported["class_counts"]["resistor"] == 2
    assert exported["post_hoc_query_eval"] == score
    assert path.read_bytes() == original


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
    "找电阻和各类元件", "只找左半边的电阻和各类元件", "找各类电子器件和电阻",
    "找电阻和元件", "找元件和电阻", "find resistors and components",
    "查找元件和电阻", "统计左半边的元件和电阻", "请在图像左侧找出器件和电阻",
    "find six resistors", "count 6 resistors", "count 6 resistors in the left half",
    "count all 6 resistors", "find 6 resistors among all components",
    "从所有元件中只找电阻和各类元件",
    "找出不是电阻的所有元件", "不识别电阻", "do not detect resistors",
    "找电阻和所有PCB器件", "找电阻和所有 元器件", "count resistors and all PCB components",
    "找电阻和所有元件", "找电阻和所有电子元器件", "找左半边的电阻和所有元件",
    "找全部的电子元件和电阻", "count resistors and all visible components",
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
    for text in ("找电阻元件和电容", "find resistor components and capacitors"):
        assert set(parse_composite_query(text)["target_classes"]) == {"capacitor", "resistor"}


@pytest.mark.parametrize("query", [
    "找出所有元器件中的电阻", "从全部器件中只找电阻", "从所有元器件中只找电阻",
    "Find resistors among all components", "从所有元件中只找电阻", "从全部电子元器件中只找电阻",
])
def test_explicit_subset_beats_search_pool(tmp_path, query):
    svc, jid = _setup_service_with_job(str(tmp_path))
    path = svc.jobs_dir / jid / "job_result.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    job["roi"] = {"offset_x": 0, "offset_y": 0}
    path.write_text(json.dumps(job), encoding="utf-8")
    result = svc.execute_composite_query(job_id=jid, query_text=query)
    assert result["query_spec"]["target_classes"] == ["resistor"]
    assert result["predicted_count"] == 3


@pytest.mark.parametrize("raw,spatial,warn", [
    ("找电阻和散热片", False, True),
    ("只找贴片电阻", False, True),
    ("只找左半边的色环电阻", True, True),
    ("找大于10kΩ的电阻", False, True),
    ("只找左半边的电阻和散热片", True, True),
    ("只找右半边的电阻", True, True),
    ("找电容", False, True),
    (None, False, True),
    ("Count all resistors", False, False),
    ("count resistors in the left-half", True, False),
])
def test_saved_instruction_scope_on_read_score_and_export(tmp_path, raw, spatial, warn):
    from pcb_vlm.evaluation.language_instruction import parse_pcb_language_instruction
    from pcb_vlm.evaluation.spatial_experiment import parse_spatial_pcb_instruction

    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    data = json.loads(path.read_text(encoding="utf8"))
    # Old parsers kept the request verbatim but built a resistor-only prompt.
    spec = (parse_spatial_pcb_instruction("只找左半边的电阻") if spatial
            else parse_pcb_language_instruction("找电阻"))
    spec["raw_instruction"] = raw
    data.update(mode="W", instruction_spec=spec, predictions=data["predictions"][:1],
                kept_predictions_count=1, class_counts={"resistor": 1}, technical_complete=True,
                model_display_name="Fixture", model_key="fixture", mode_display_name="Fixture",
                pre_verifier_candidates=None, roi=dict(offset_x=50, offset_y=0, width=900, height=1000, tile_count=1))
    path.write_text(json.dumps(data), encoding="utf8")
    original = path.read_bytes()
    fresh = service.get_job_result(job)
    assert bool(fresh.get("scope_warning")) == warn
    assert path.read_bytes() == original
    scored = service.evaluate_job_with_coco(job_id=job, coco_gt=_make_base_coco())
    assert scored["post_hoc_eval"]["single_class_eval"]["f1"] == 1.0
    saved = path.read_bytes()
    exported = json.loads(service.export_job(job_id=job, kind="json")[0])
    for result in (scored, service.get_job_result(job), exported):
        assert result["instruction_spec"] == spec and result["predictions"] == data["predictions"]
        assert result["post_hoc_eval"] == scored["post_hoc_eval"]
        assert bool(result.get("scope_warning")) == warn
    summary = service.export_job(job_id=job, kind="summary_md")[0].decode("utf8")
    if warn:
        assert exported["scope_warning"] in summary
        assert "resistor" in exported["scope_warning"]
        assert ("左半" if spatial else "全图") in exported["scope_warning"]
    else:
        assert "原指令" not in summary
    assert path.read_bytes() == saved


def test_unsupported_constraints_do_not_save_partial_queries(tmp_path):
    service, job = _setup_service_with_job(str(tmp_path))
    folder = service.jobs_dir / job
    path = folder / "job_result.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["roi"] = {"offset_x": 0, "offset_y": 0}
    path.write_text(json.dumps(data), encoding="utf8")
    before = path.read_bytes()
    for text in ("找电阻和各类元件", "count 6 resistors", "find six resistors",
                 "只找电解电容", "除MOSFET外的所有器件", "所有器件但不要单片机"):
        with pytest.raises(DemoError) as exc:
            service.execute_composite_query(job_id=job, query_text=text)
        assert exc.value.status_code == 400
    assert not list((folder / "composite_queries").glob("*.json"))
    assert path.read_bytes() == before


@pytest.mark.parametrize("target", [
    "贴片电容", "电解电容", "钽电容", "贴片电阻", "色环电阻", "排阻", "功率电感", "贴片电感",
    "磁珠", "场效应管", "三极管", "MOSFET", "MOS 管", "稳压二极管", "肖特基二极管", "稳压管",
    "微控制器", "单片机", "主控芯片", "electrolytic capacitors", "SMD resistors", "MOSFETs",
])
def test_subtype_never_selects_or_excludes_its_entire_class(target):
    from pcb_vlm.evaluation.language_instruction import parse_pcb_language_instruction
    from pcb_vlm.evaluation.spatial_experiment import parse_spatial_pcb_instruction

    for result in (
        parse_pcb_language_instruction("只找" + target),
        parse_spatial_pcb_instruction("只找左半边的" + target),
        parse_composite_query("找电阻和" + target),
        parse_composite_query("除" + target + "外的所有器件"),
        parse_composite_query("所有器件但不要" + target),
    ):
        assert not result["ok"] and "子类" in result["error_message"]


@pytest.mark.parametrize("name,label", [
    ("电阻器", "resistor"), ("电容器", "capacitor"), ("电感器", "inductor"),
    ("晶体管", "transistor"), ("二极管", "diode"), ("芯片", "ic"),
])
def test_whole_class_names_remain_valid_for_both_polarities(name, label):
    assert parse_composite_query("只找" + name)["target_classes"] == [label]
    other = parse_composite_query("除" + name + "外的所有器件")["target_classes"]
    assert len(other) == 5 and label not in other


def test_ambiguous_all_classes_request_does_not_silently_expand():
    assert len(parse_composite_query("找出所有器件")["target_classes"]) == 6
    assert not parse_composite_query("统计所有器件和电阻")["ok"]
    assert set(parse_composite_query("找所有器件中的电容和电阻")["target_classes"]) == {"capacitor", "resistor"}


@pytest.mark.parametrize("flag", ["iscrowd", "ignore"])
def test_unsupported_instance_flags_do_not_replace_scores(tmp_path, flag):
    svc, jid = _setup_service_with_job(str(tmp_path))
    path = svc.jobs_dir / jid / "job_result.json"
    gt = _make_base_coco()
    svc.evaluate_job_with_coco(job_id=jid, coco_gt=gt)
    before = path.read_bytes()
    gt["annotations"][0][flag] = 1
    with pytest.raises(DemoError, match=flag):
        svc.evaluate_job_with_coco(job_id=jid, coco_gt=gt)
    assert path.read_bytes() == before


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("half,count", [("左", 1), ("左", 2), ("右", 2)])
def test_live_spatial_score_tracks_offline_strict_f1(tmp_path, partial, half, count):
    from pcb_vlm.evaluation.spatial_experiment import (
        parse_spatial_pcb_instruction, score_spatial_arm_against_gt,
    )
    svc, jid = _setup_service_with_job(str(tmp_path))
    path = svc.jobs_dir / jid / "job_result.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    gt = _make_base_coco()
    if not partial:
        gt.pop("eval_windows")
        gt.pop("eval_scope")
    gt["annotations"][1]["category_id"] = 2
    # Touching the split exactly belongs to the right half in original coordinates.
    gt["annotations"][1]["bbox"] = [490, 100, 20, 20]
    boxes = [job["predictions"][i] for i in (0, 2)]
    spec = parse_spatial_pcb_instruction(f"只找{half}半边的电阻并计数")
    preds = list(boxes[:count])
    if partial:
        preds.append(job["predictions"][3])  # Unannotated area
    job.update(mode="W", instruction_spec=spec, predictions=preds, kept_predictions_count=len(preds),
               technical_complete=True, model_display_name="Fixture", model_key="fixture",
               mode_display_name="Fixture", pre_verifier_candidates=None,
               roi=dict(offset_x=50, offset_y=0, width=900, height=1000, tile_count=1),
               post_hoc_eval={"whole_board_f1_valid": True}, gt_loaded=True)
    path.write_text(json.dumps(job), encoding="utf-8")
    assert not svc.get_job_result(jid)["gt_loaded"]
    result = svc.evaluate_job_with_coco(job_id=jid, coco_gt=gt)["post_hoc_eval"]
    reference = score_spatial_arm_against_gt(
        same_class_preds=boxes[:count], unauthorized_preds=[], gt_boxes_for_class=boxes,
        image_width=1000, region_mode=spec["region_mode"],
    )
    assert not result["whole_board_f1_valid"]
    assert len(result["gts"]) == 1
    assert len(result["predictions_matched"]) == count
    assert result["spatial_scope"]["cross_region_violation_count"] == count - 1
    for score in (result["metrics"], result["single_class_eval"]):
        assert (score["tp"], score["fp"], score["fn"]) == (1, count - 1, 0)
        assert score["f1"] == reference["strict_f1"]
    assert svc.get_job_result(jid)["post_hoc_eval"]["spatial_scope"] == result["spatial_scope"]
    md = svc.export_job(job_id=jid, kind="summary_md")[0].decode()
    assert "空间指令严格评分" in md and f"跨区框 {count-1}" in md
    assert "同板全 6 类" not in md


@pytest.mark.parametrize("text", [
    "找出电容左边的电阻", "只找电容左侧的电阻", "找出IC右边的电阻", "找芯片的上侧电容",
    "只统计左半边的光耦", "只统计左半边的 USB 端口", "找电阻和光耦", "count resistors and USB ports",
    "只看电容，不数电阻", "请别数电感", "不看电阻", "找左25%的电阻", "找左侧25%的电阻",
    "找下半边 ３０％ 的芯片", "上侧百分之二十五的电容", "resistors in the left half, 25 percent",
    "找出电阻周围的电容", "电阻与电容之间的芯片", "请标出电阻旁的电容", "找中部的电容",
    "count resistors to the right of the IC", "count resistors on the left side of a capacitor",
    "find resistors on the right", "find resistors on the LHS of the board",
    "capacitors around the IC", "detect resistors in the centre", "count resistors next to the IC",
    "请找芯片正左侧的电阻", "找靠近电感的电容",
    "只要电容，电阻除外", "count resistors outside the left half",
    "找电阻和电池", "find resistors and batteries", "只找上方的电阻",
    "只统计图像左1/3内的电阻", "右侧三分之一的电容", "count resistors in the top third",
    "count resistors in the bottom-quarter", "count resistors on the right hand side",
    "只要电容，跳过电阻", "找电容，滤掉电阻", "count non-resistors",
    "resistors in the top-side", "resistors in the left-region", "找电阻和发光二极管",
    "只要电容，不计电阻", "不计电阻", "找电阻和LED", "找电阻和 LED", "电阻和connector",
    "找出右半边的电阻和整块PCB上的电容", "右半边和整块 PCB 上的电阻",
    "right-half resistors and whole-PCB capacitors", "右半边电阻和全PCB电阻",
    "skip resistors", "count non-resistors in the left half",
    "左边找电阻，全板找电容", "右半边找电阻，整图找电阻",
    "resistors in the left half and capacitors on the whole board",
])
def test_reject_unclear_scope_before_saving(tmp_path, text):
    from pcb_vlm.evaluation.language_instruction import parse_pcb_language_instruction
    from pcb_vlm.evaluation.spatial_experiment import parse_spatial_pcb_instruction

    for parser in (parse_composite_query, parse_pcb_language_instruction, parse_spatial_pcb_instruction):
        assert not parser(text)["ok"]
    service, job = _setup_service_with_job(str(tmp_path))
    with pytest.raises(DemoError):
        service.execute_composite_query(job_id=job, query_text=text)
    assert not list((service.jobs_dir / job / "composite_queries").glob("*.json"))


@pytest.mark.parametrize("half", ["right half", "right-half", "right‑half", "right - half"])
def test_same_region_with_or_without_hyphen(half):
    from pcb_vlm.evaluation.language_instruction import parse_pcb_language_instruction
    from pcb_vlm.evaluation.spatial_experiment import parse_spatial_pcb_instruction

    text = "count resistors in the " + half
    for parser in (parse_composite_query, parse_spatial_pcb_instruction):
        assert parser(text)["region_mode"] == "right_half"
    assert not parse_pcb_language_instruction(text)["ok"]
    assert parse_composite_query(text)["raw_query"] == text


@pytest.mark.parametrize("region", ["top half", "bottom-half", "upper half", "lower-half"])
def test_vertical_regions_cannot_silently_become_full_board(region):
    from pcb_vlm.evaluation.language_instruction import parse_pcb_language_instruction
    from pcb_vlm.evaluation.spatial_experiment import parse_spatial_pcb_instruction

    text = f"count resistors in the {region}"
    for parser in (parse_pcb_language_instruction, parse_spatial_pcb_instruction):
        assert not parser(text)["ok"]
    expected = "top_half" if region.startswith(("top", "upper")) else "bottom_half"
    assert parse_composite_query(text)["region_mode"] == expected


def test_mixed_language_targets_preserve_boundaries():
    assert set(parse_composite_query("找电阻和capacitors")["target_classes"]) == {"resistor", "capacitor"}
    assert parse_composite_query("找整块PCB上的IC")["target_classes"] == ["ic"]
    assert "ic" not in parse_composite_query("除IC外的所有器件")["target_classes"]
    assert parse_composite_query("找transistors")["target_classes"] == ["transistor"]
    assert parse_composite_query("找MOS管")["error_code"] == "out_of_scope_class"


def test_legacy_ambiguous_mapping_is_archived_on_read(tmp_path):
    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    coco = _make_base_coco()
    coco["images"][0].pop("sha256")
    raw = service.evaluate_job_with_coco(job_id=job, coco_gt=coco)
    assert service.get_job_result(job)["post_hoc_eval"]["unique_original_filename"]
    raw.update(roi=dict(offset_x=0, offset_y=0, width=1000, height=1000, tile_count=1),
               technical_complete=True, model_display_name="Fixture", model_key="fixture",
               mode_display_name="Fixture", kept_predictions_count=len(raw["predictions"]))
    raw.pop("filename_normalized")
    raw["post_hoc_eval"].pop("unique_original_filename")
    path.write_text(json.dumps(raw), encoding="utf8")
    before = path.read_bytes()
    data = json.loads(service.export_job(job_id=job, kind="json")[0])
    assert not data["gt_loaded"] and "post_hoc_eval" not in data
    assert data["legacy_post_hoc_eval"] == raw["post_hoc_eval"]
    summary = service.export_job(job_id=job, kind="summary")[0].decode()
    assert "历史评分待复核" in summary and "F1=" not in summary
    assert before == path.read_bytes()
    service.evaluate_job_with_coco(job_id=job, coco_gt=coco, confirm_manual_mapping=True)
    assert service.get_job_result(job)["gt_loaded"]


def test_unverified_standalone_and_ambiguous_legacy_query(tmp_path):
    service, job = _setup_service_with_job(str(tmp_path))
    directory = service.jobs_dir / job
    path = directory / "job_result.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    raw["roi"] = {"image_path": "unused", "offset_x": 0, "offset_y": 0}
    path.write_text(json.dumps(raw), encoding="utf8")
    query = service.execute_composite_query(job_id=job, query_text="只要电容")
    args = dict(job_id=job, query_id=query["query_id"])
    coco = _make_base_coco()
    coco["images"][0].pop("sha256")
    scored = service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco)
    assert service.get_composite_query(**args)["gt_loaded"]
    file = directory / "composite_queries" / (query["query_id"] + ".json")
    scored["post_hoc_query_eval"].pop("unique_original_filename")
    file.write_text(json.dumps(scored), encoding="utf8")
    assert not service.get_composite_query(**args)["gt_loaded"]
    scored["post_hoc_query_eval"]["unique_original_filename"] = True
    scored["query_spec"]["raw_query"] = "只要电容，跳过电阻"
    file.write_text(json.dumps(scored), encoding="utf8")
    stale = service.get_composite_query(**args)
    assert not stale["gt_loaded"] and "legacy_post_hoc_query_eval" in stale
    assert stale["legacy_post_hoc_query_eval"] == scored["post_hoc_query_eval"]
    with pytest.raises(DemoError, match="重新查询"):
        service.evaluate_composite_query_posthoc_gt(**args, coco_gt=coco)


@pytest.mark.parametrize("text", [
    "count resistors outside the left half", "电容左侧的电阻", "找右半边电阻", "找左半边贴片电阻", "",
])
def test_stale_history_cannot_export_even_without_a_score(tmp_path, text):
    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    result = json.loads(path.read_text(encoding="utf8"))
    result["roi"] = {"image_path": "unused", "offset_x": 0, "offset_y": 0}
    path.write_text(json.dumps(result), encoding="utf8")
    query = service.execute_composite_query(job_id=job, query_text="找左半边电阻")
    args = dict(job_id=job, query_id=query["query_id"])
    file = path.parent / "composite_queries" / (query["query_id"] + ".json")
    query["query_spec"]["raw_query"] = text
    file.write_text(json.dumps(query), encoding="utf8")
    before = file.read_bytes(), path.read_bytes()
    history = service.get_latest_composite_query(job_id=job)
    assert history["scope_warning"] and history["query_spec"]["raw_query"] == text
    for export in (service.export_composite_query_json, service.export_composite_query_overlay):
        with pytest.raises(DemoError, match="重新查询"):
            export(**args)
    with pytest.raises(DemoError, match="重新查询"):
        service.evaluate_composite_query_posthoc_gt(**args, coco_gt=_make_base_coco())
    assert before == (file.read_bytes(), path.read_bytes())


@pytest.mark.parametrize("text, region", [
    ("请在图像左侧找出电容和电阻", "left_half"),
    ("找电阻和电容，只统计右侧", "right_half"),
    ("find resistors in the right half of the PCB", "right_half"),
    ("count resistors on the left side of the board", "left_half"),
    ("find capacitors in the upper half", "top_half"),
])
def test_board_regions_still_filter_normally(text, region):
    assert parse_composite_query(text)["region_mode"] == region


@pytest.mark.parametrize("text,target", [
    ("请统计一下这张图上有多少颗电容", "capacitor"),
    ("给我标出所有的电阻", "resistor"),
    ("找出该图中的所有电阻", "resistor"),
    ("在这块PCB上找到所有的IC芯片", "ic"),
])
def test_common_request_phrases_preserve_target(text, target):
    assert parse_composite_query(text)["target_classes"] == [target]
    assert not parse_composite_query(text + "和未知元件")["ok"]


@pytest.mark.parametrize("text", [
    "只统计左半边的未知目标", "统计右半边全部未知元件", "只统计左半边", "找左半边所有器件中的光耦",
    "count mystery components in the right half", "count all components and unknowns",
])
def test_region_or_count_alone_does_not_imply_six_classes(text):
    assert not parse_composite_query(text)["ok"]


@pytest.mark.parametrize("text", [
    "只统计左半边所有器件", "统计左半边的元件", "左半边所有六类电子元器件",
    "Count all components in the left half of the PCB", "left-half components",
    "count all six components in the left half", "统计左半边各类元件",
])
def test_explicit_component_group_is_still_supported(text):
    spec = parse_composite_query(text)
    assert spec["ok"] and spec["region_mode"] == "left_half"
    assert len(spec["target_classes"]) == 6


@pytest.mark.parametrize("text,original", [
    ("找电阻和各类元件", "找电阻"),
    ("count 6 resistors", "count resistors"),
    ("只统计左半边的光耦", "只统计左半边所有器件"),
    ("只看电容，不数电阻", "电容和电阻"),
    ("找左25%的电阻", "找电阻"),
    ("找左侧25%的电阻", "找左半边的电阻"),
])
def test_previous_fallback_scope_cannot_keep_its_score(tmp_path, text, original):
    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["roi"] = {"offset_x": 0, "offset_y": 0}
    path.write_text(json.dumps(data), encoding="utf8")
    query = service.execute_composite_query(job_id=job, query_text=original)
    args = dict(job_id=job, query_id=query["query_id"])
    scored = service.evaluate_composite_query_posthoc_gt(**args, coco_gt=_make_base_coco())
    scored["query_spec"]["raw_query"] = text
    saved = path.parent / "composite_queries" / (query["query_id"] + ".json")
    saved.write_text(json.dumps(scored), encoding="utf8")
    before = saved.read_bytes(), path.read_bytes()
    history = service.get_latest_composite_query(job_id=job)
    assert history["scope_warning"] and not history["gt_loaded"]
    assert history["legacy_post_hoc_query_eval"] == scored["post_hoc_query_eval"]
    with pytest.raises(DemoError, match="重新查询"):
        service.evaluate_composite_query_posthoc_gt(**args, coco_gt=_make_base_coco())
    for export in (service.export_composite_query_json, service.export_composite_query_overlay):
        with pytest.raises(DemoError, match="重新查询"):
            export(**args)
    assert before == (saved.read_bytes(), path.read_bytes())


@pytest.mark.parametrize("calls", [0, 1, None])
def test_historical_verifier_evidence_overrides_mode(tmp_path, calls):
    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    data = json.loads(path.read_text(encoding="utf8"))
    verification = {} if calls is None else {"verifier_unique_calls": calls}
    data.update(mode="COMPOSITE_YOLO_QWEN3", roi={"offset_x": 0, "offset_y": 0},
                composite_metadata={"vlm_bounded_verification": verification, "qwen3_participated": True})
    path.write_text(json.dumps(data), encoding="utf8")
    query = service.execute_composite_query(job_id=job, query_text="只看电容")
    args = dict(job_id=job, query_id=query["query_id"])
    query.update(qwen3_participated=True, base_job_vlm_calls_count=0,
                 execution_path="composite_with_qwen3_bounded_verify")
    query["model_participation"] = {"stage2_vlm_bounded_verify": True}
    saved = path.parent / "composite_queries" / (query["query_id"] + ".json")
    saved.write_text(json.dumps(query), encoding="utf8")
    before = saved.read_bytes(), path.read_bytes()
    active = None if calls is None else calls > 0
    result = json.loads(service.export_job(job_id=job, kind="json")[0])
    assert result["composite_metadata"]["qwen3_participated"] is active
    for q in (service.get_latest_composite_query(job_id=job),
              json.loads(service.export_composite_query_json(**args)[0])):
        assert q["base_job_vlm_calls_count"] == calls
        assert q["model_participation"]["stage2_vlm_bounded_verify"] is active
        assert q["qwen3_participated"] is active
        assert (q["execution_path"] == "composite_with_qwen3_bounded_verify") == bool(active)
    assert before == (saved.read_bytes(), path.read_bytes())


@pytest.mark.parametrize("model", ["qwen3", "qwen2", "deepseek"])
def test_single_image_filter_export_uses_base_model_not_yolo(tmp_path, model):
    service, job = _setup_service_with_job(str(tmp_path))
    path = service.jobs_dir / job / "job_result.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    raw.update(mode="W", phase2_path="V", model_key=model, roi={"offset_x": 0, "offset_y": 0},
               calls=[dict(raw_text="[]", eos_hit=True, truncated_512=False, dropped_invalid=0,
                           parse_status="ok", parsed_items=[], explicit_empty=True)],
               predictions=[], class_counts={})
    path.write_text(json.dumps(raw), encoding="utf8")
    original = path.read_bytes()
    q = service.execute_composite_query(job_id=job, query_text="左半边的电阻")
    blob = service.export_composite_query_json(job_id=job, query_id=q["query_id"])[0]
    doc = json.loads(blob)
    assert doc["model_participation"] == {"base_model": model, "base_model_calls": 1, "filter_model_calls": 0}
    assert doc["qwen3_participated"] is (model == "qwen3")
    assert not doc["gpu_called_for_query"] and "VLM" in doc["filter_source"]
    assert doc["weight_identity"]["class_conf_thresholds"] is None
    assert doc["weight_identity"]["detector_preset"] is None
    assert doc["weight_identity"]["weights_sha256"] is None
    assert b"R15" not in blob and b"yolo11n" not in blob
    assert path.read_bytes() == original
