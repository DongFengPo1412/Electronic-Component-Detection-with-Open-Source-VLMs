"""Offline contract tests. These tests use synthetic inputs, no real weights or images."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_cpu_board import CLASSES, benchmark, verify_query
from benchmark_cpu_cohort import PINNED, run
from pcb_vlm.evaluation import composite_detector as cd
from pcb_vlm.evaluation.final_demo_service import DemoError, LiveDemoService


def test_input_allowlist_rejects_before_creating_outputs(tmp_path):
    path = tmp_path / "other.png"
    path.write_bytes(b"wrong")
    work, output = tmp_path / "work", tmp_path / "out"
    with pytest.raises(ValueError, match="S20"):
        benchmark(path, path, work, output)
    for tag in PINNED:
        (tmp_path / f"{tag}_front.png").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="cohort"):
        run(tmp_path, path, work, output)
    assert not work.exists() and not output.exists()


def test_cpu_is_opt_in_and_not_a_fallback(tmp_path, monkeypatch):
    dummy = tmp_path / "dummy"
    dummy.write_bytes(b"no real model")
    common = dict(image_path=dummy, board_id="fixture", weights_path=dummy,
                  expected_weights_sha256=hashlib.sha256(dummy.read_bytes()).hexdigest(),
                  output_dir=tmp_path / "runs", precomputed_roi_tiles={}, overlay_dir="")
    gate_calls = []

    def gate(a, b):
        gate_calls.append((a, b))
        return {"passed": False}

    with pytest.raises(RuntimeError, match="GPU VRAM gate failed"):
        cd.run_yolo11n_class_aware_board(**common, gpu_gate_fn=gate)
    assert gate_calls == [(4096.0, 6144.0)]
    assert not json.loads((tmp_path / "runs" / "gpu_gate.json").read_text())["passed"]
    with pytest.raises(ValueError, match="Unsupported YOLO device"):
        cd.run_yolo11n_class_aware_board(**common, device="auto")

    def reached_loader(path):
        raise RuntimeError("CPU reached loader")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=reached_loader))
    monkeypatch.setattr(cd, "query_nvidia_smi_used_mib", lambda _: pytest.fail("GPU probe"))
    common["output_dir"] = tmp_path / "cpu"
    with pytest.raises(RuntimeError, match="CPU reached loader"):
        cd.run_yolo11n_class_aware_board(**common, device="cpu", gpu_gate_fn=gate)
    assert gate_calls == [(4096.0, 6144.0)]
    assert not (tmp_path / "cpu" / "gpu_gate.json").exists()


def test_plan_records_actual_cpu_policy_and_preserves_gpu_default(tmp_path, monkeypatch):
    svc = LiveDemoService(workspace_root=tmp_path, composite_yolo_runner=lambda: None)
    monkeypatch.setattr(svc, "_resolve_upload_tiles_for_geometry", lambda *a, **kw: [])
    meta = dict(upload_id="test", board_id="test", orig_wh=[50, 50], roi_width=50,
                roi_height=50, roi_offset_x=0, roi_offset_y=0, source_image_path="mock")
    params = dict(job_id="test", meta=meta, model_key="yolo11n_composite", mode="COMPOSITE_YOLO")
    default = svc._build_single_job_plan(**params)
    assert default["models"]["yolo11n"].get("device", "cuda:0") == "cuda:0"
    svc.runtime_config["composite_yolo_device"] = "cpu"
    cpu = svc._build_single_job_plan(**params)
    assert cpu["models"]["yolo11n"]["device"] == "cpu"
    assert cpu["inference_config"]["dtype"] == "float32"
    assert cpu["inference_config"]["quantization"] == "fp32"
    op = cpu["yolo_operating_point"]
    assert op == default["yolo_operating_point"]
    assert op["tile_agnostic_nms"] is False and op["primary_top_k"] is None
    assert op["cross_tile_class_wise_nms_iou"] == 0.5 and op["conf_official"] == 0.25
    with pytest.raises(DemoError, match="CPU"):
        svc._build_single_job_plan(**params, detector_preset="wacv_yolo11n")
    svc.runtime_config["composite_yolo_device"] = "auto"
    with pytest.raises(DemoError, match="composite_yolo_device"):
        svc._build_single_job_plan(**params)


def test_verify_export_checks_identity_counts_and_boundary():
    left = dict(label="resistor", bbox_xyxy=[0, 10, 48, 20], score=0.4)
    midpoint = dict(left, bbox_xyxy=[10, 10, 90, 20])
    shared = dict(job_id="abc", upload_id="up", source_image_sha256="123", orig_wh=[100, 100])
    record = dict(shared, predictions=[left, midpoint])
    query = dict(shared, predictions=[left], class_counts={k: int(k == "resistor") for k in CLASSES},
                 predicted_count=1, gt_loaded=False, gpu_called_for_query=False,
                 query_spec=dict(region_mode="left_half", target_classes=["resistor"]))
    verify_query(record, query)
    with pytest.raises(ValueError, match="mismatch"):
        verify_query(record, dict(query, source_image_sha256="bad"))
    with pytest.raises(ValueError, match="spatial"):
        verify_query(record, dict(query, predictions=[midpoint]))
    with pytest.raises(ValueError, match="count"):
        verify_query(record, dict(query, class_counts={}))
    with pytest.raises(ValueError, match="invalid box"):
        verify_query(record, dict(query, predictions=[dict(left, bbox_xyxy=[1, 1, 101, 5])]))
