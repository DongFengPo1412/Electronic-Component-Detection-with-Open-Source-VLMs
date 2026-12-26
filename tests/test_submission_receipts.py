"""Local, synthetic tests for the submission journal. No detector is invoked."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
import uuid

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_cpu_board import loopback
from pcb_vlm.evaluation.final_demo_service import DemoError, LiveDemoService
from pcb_vlm.evaluation import submission_receipts as sr


BODY = {"model_key": "yolo11n_composite", "mode": "COMPOSITE_YOLO", "upload_id": "up_test"}
ROUTE = "/api/jobs"


def never():
    pytest.fail("duplicate dispatch")


@pytest.mark.parametrize("route,key", [
    ("jobs", "job_id"), ("jobs/instruct", "job_id"), ("experimental/spatial_job", "job_id"),
    ("comparisons", "comparison_id"),
])
def test_durable_http_receipts(tmp_path, monkeypatch, route, key):
    calls = []

    def dispatch(_self, **kwargs):
        calls.append(kwargs["upload_id"])
        return {key: "id_" + str(len(calls)), "upload_id": kwargs["upload_id"]}

    monkeypatch.setattr(LiveDemoService, "submit_comparison" if key == "comparison_id" else "submit_job", dispatch)
    token = str(uuid.uuid4())
    headers = {"X-Submission-ID": token}
    read_url = "submission_receipts/" + token
    with loopback(tmp_path) as req:
        req(read_url, status=404)
        req(route, BODY, {"X-Submission-ID": "bad"}, status=400)
        assert req(route, BODY, headers, status=202)[key] == "id_1"
        assert req(read_url) == {"request_id": token, "upload_id": "up_test", key: "id_1"}
    with loopback(tmp_path) as req:
        assert req(read_url)[key] == "id_1"
        assert req(route, dict(reversed(list(BODY.items()))), headers, status=202)[key] == "id_1"
        req(route, dict(BODY, upload_id="other"), headers, status=409)
        req(route, dict(BODY, mode="other"), headers, status=409)
        req("jobs/instruct" if route == "jobs" else "jobs", BODY, headers, status=409)
        assert calls == ["up_test"]
        # An older client without a request key retains the original behavior.
        assert req(route, BODY, status=202)[key] == "id_2"
    with loopback(tmp_path / "another_workspace") as req:
        req(read_url, status=404)
        assert req(route, BODY, headers, status=202)[key] == "id_3"
    assert len(calls) == 3


def test_exclusive_claim_and_ambiguous_result(tmp_path):
    entered, release = Event(), Event()
    token = str(uuid.uuid4())

    def blocked():
        entered.set()
        assert release.wait(5)
        return {"upload_id": "up_test", "job_id": "job_ok"}

    def retry():
        with pytest.raises(DemoError) as raised:
            sr.SubmissionReceipts(tmp_path).submit(token, ROUTE, BODY, never)
        return raised.value.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        first = pool.submit(sr.SubmissionReceipts(tmp_path).submit, token, ROUTE, BODY, blocked)
        try:
            assert entered.wait(5)
            concurrent = [pool.submit(retry) for _ in range(8)]
            assert [x.result() for x in concurrent] == [503] * 8
        finally:
            release.set()
        assert first.result()["job_id"] == "job_ok"
    assert sr.SubmissionReceipts(tmp_path).submit(token, ROUTE, BODY, never)["job_id"] == "job_ok"


@pytest.mark.parametrize("failure", ["crash", "disk_full", "bad_id", "rejected", "wrong_upload"])
def test_no_redelivery_if_dispatch_fails(tmp_path, monkeypatch, failure):
    token = str(uuid.uuid4())
    if failure == "disk_full":
        writer = sr._write_once

        def fail_accept(path, record):
            if path.name == "outcome.json":
                raise OSError("no space")
            writer(path, record)

        monkeypatch.setattr(sr, "_write_once", fail_accept)

    def broken():
        if failure == "crash":
            raise RuntimeError("unknown after dispatch")
        if failure == "rejected":
            raise DemoError("refused", status_code=409)
        return {"job_id": None if failure == "bad_id" else "job_ok",
                "upload_id": "other" if failure == "wrong_upload" else "up_test"}

    with pytest.raises((RuntimeError, DemoError)):
        sr.SubmissionReceipts(tmp_path).submit(token, ROUTE, BODY, broken)
    restarted = sr.SubmissionReceipts(tmp_path)
    for lookup in [lambda: restarted.get(token), lambda: restarted.submit(token, ROUTE, BODY, never)]:
        with pytest.raises(DemoError) as raised:
            lookup()
        assert raised.value.status_code == (409 if failure == "rejected" else 503)


@pytest.mark.parametrize("name", ["request.json", "outcome.json"])
@pytest.mark.parametrize("damage", ["truncated", "stale_checksum"])
def test_corrupt_record_not_overwritten(tmp_path, name, damage):
    token = str(uuid.uuid4())
    store = sr.SubmissionReceipts(tmp_path)
    store.submit(token, ROUTE, BODY, lambda: {"job_id": "job_ok", "upload_id": "up_test"})
    path = store.root / token / name
    if damage == "truncated":
        path.write_bytes(b"{")
    else:
        data = json.loads(path.read_bytes())
        data["record"]["job_id"] = "another"
        path.write_text(json.dumps(data), encoding="utf-8")
    damaged = path.read_bytes()
    for lookup in [lambda: store.get(token), lambda: store.submit(token, ROUTE, BODY, never)]:
        with pytest.raises(DemoError) as raised:
            lookup()
        assert raised.value.status_code == 503
    assert damaged == path.read_bytes()
