import json
import os
from pathlib import Path
from types import SimpleNamespace

from pcb_vlm.evaluation.final_demo_service import LiveDemoService


def test_latest_query_uses_creation_order_and_rejects_ambiguous_legacy_records(tmp_path):
    job = "job_current"
    folder = tmp_path / "composite_queries"
    folder.mkdir()
    service = SimpleNamespace(
        _job_dir=lambda job_id: tmp_path,
        get_composite_query=lambda *, job_id, query_id: (job_id, query_id),
    )

    def write(query, timestamp=None, job_id=job):
        p = folder / f"{query}.json"
        p.write_text(json.dumps({
            "query_id": query, "job_id": job_id,
            "created_at": "2026-12-18T12:00:00+0000",
            "created_at_ns": timestamp,
        }), encoding="utf-8")
        return p

    latest = lambda: LiveDemoService.get_latest_composite_query(service, job_id=job)
    original = write("cq_original", 100)
    write("cq_latest", 200)
    write("cq_other_job", 500, "job_other")
    os.utime(original, (3_000_000_000, 3_000_000_000))
    assert latest() == (job, "cq_latest")
    write("cq_ambiguous")
    assert latest() is None
