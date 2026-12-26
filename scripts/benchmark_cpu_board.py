"""Single-board CPU benchmark for an already-used S20 development image.

Example: python scripts/benchmark_cpu_board.py --image PATH --weights PATH
    --work NEW_PRIVATE_CACHE_DIRECTORY --output NEW_PRIVATE_EVIDENCE_DIRECTORY

The real loopback HTTP service runs one R15 job, without GT, browser, network
dependencies, VLM or training. Verify detector outputs and persisted exports,
not accuracy or generalization. Keep the results private (paths and previews).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from http.client import HTTPConnection

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fics_final_demo import create_demo_server
from pcb_vlm.evaluation.final_demo_service import DEFAULT_FICS_R15_WEIGHTS_SHA256

S20_SHA256 = "4bc350058d1a6c7c22585d9a742a5acf0622261d48c94c77a65f726fd9e45061"
CLASSES = {"capacitor", "resistor", "inductor", "ic", "diode", "transistor"}
QUERY = "只找电阻，但只统计左半边"
MODE = "COMPOSITE_YOLO"


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    if not isinstance(data, bytes):
        data = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    with path.open("xb") as handle:
        handle.write(data)


def recount(document, width, height):
    counts = Counter()
    for box in document["predictions"]:
        x1, y1, x2, y2 = box["bbox_xyxy"]
        require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "invalid box")
        require(box["label"] in CLASSES and 0.25 <= box["score"] <= 1, "invalid label or score")
        counts[box["label"]] += 1
    full = {key: counts[key] for key in sorted(CLASSES)}
    require(document["class_counts"] == full, "count mismatch")
    return full


def verify_query(result, query):
    width, height = result["orig_wh"]
    for field in ("job_id", "upload_id", "source_image_sha256", "orig_wh"):
        require(result[field] == query[field], f"query mismatch: {field}")
    require(not query["gt_loaded"] and not query["gpu_called_for_query"], "query provenance")
    require(query["query_spec"]["region_mode"] == "left_half", "wrong region")
    require(query["query_spec"]["target_classes"] == ["resistor"], "wrong class")
    recount(query, width, height)

    def key(box):
        return box["label"], tuple(box["bbox_xyxy"]), box["score"]

    expected = Counter(key(p) for p in result["predictions"]
                       if p["label"] == "resistor" and p["bbox_xyxy"][0] + p["bbox_xyxy"][2] < width)
    require(Counter(map(key, query["predictions"])) == expected, "spatial query box mismatch")
    require(sum(expected.values()) == query["predicted_count"], "query total mismatch")


@contextmanager
def loopback(work):
    server = create_demo_server(workspace_root=work / "service", runtime_config_path=work / "runtime.json",
                                host="127.0.0.1", port=0, allow_port_fallback=False)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()

    def request(path, data=None, headers=None, status=200, raw=False):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=90)
        try:
            if isinstance(data, dict):
                data = json.dumps(data).encode()
            connection.request("GET" if data is None else "POST", "/api/" + path, body=data,
                               headers=headers or {})
            response = connection.getresponse()
            blob = response.read()
            require(response.status == status, f"{path} -> {response.status}: {blob[:300]!r}")
            return blob if raw else json.loads(blob)
        finally:
            connection.close()

    try:
        yield request
    finally:
        server.shutdown()
        server.server_close()
        server.demo_service.shutdown()
        thread.join()


@contextmanager
def measure_memory(stats):
    import psutil

    root = psutil.Process()
    done = threading.Event()
    stats.update(sample_period_s=0.05, peak_sum_rss_bytes=0, peak_child_rss_bytes=0, samples=0)

    def watch():
        while not done.is_set():
            rss = root.memory_info().rss
            for process in root.children(recursive=True):
                try:
                    memory = process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                rss += memory
                stats["peak_child_rss_bytes"] = max(stats["peak_child_rss_bytes"], memory)
            stats["peak_sum_rss_bytes"] = max(stats["peak_sum_rss_bytes"], rss)
            stats["samples"] += 1
            done.wait(stats["sample_period_s"])

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def benchmark(image, weights, work, output):
    raw = image.read_bytes()
    require(digest(raw) == S20_SHA256, "only the pinned S20 front development ROI is allowed")
    require(digest(weights.read_bytes()) == DEFAULT_FICS_R15_WEIGHTS_SHA256, "wrong weights")
    work.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_CONFIG_DIR=str(work / "yolo"),
                      YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    config = {"composite_yolo_device": "cpu", "models": {
        "yolo11n_fics_r15": {"local_dir": str(weights), "overlay_dir": str(work / "no_overlay")}}}
    save(work / "runtime.json", config)
    stats, seconds = {}, {}
    with loopback(work) as request:
        # A corrupt upload must not create a detection job.
        bad = request("upload", b"invalid", {"X-Filename": "corrupt.png"}, status=400)
        require(bad.get("error") and not request("jobs")["jobs"], "failed upload created a job")
        save(output / "rejected_upload_400.json", bad)
        with measure_memory(stats):
            start = time.perf_counter()
            upload = request("upload", raw, {"X-Filename": "s20_front.png"})
            uploaded = time.perf_counter()
            uid = upload["upload_id"]
            require(upload["source_image_sha256"] == S20_SHA256 and upload["orig_wh"] == [4036, 3061],
                    "wrong upload")
            token = str(uuid.uuid4())
            # Deliberately discard the 202 body. Recover the ID on a separate
            # connection without a second POST. This does not simulate a server crash.
            request("jobs", {"upload_id": uid, "model_key": "yolo11n_composite", "mode": MODE},
                    {"X-Submission-ID": token}, status=202, raw=True)
            receipt = request("submission_receipts/" + token)
            require(receipt["upload_id"] == uid and receipt["request_id"] == token, "wrong receipt")
            jid = receipt["job_id"]
            submitted = time.perf_counter()
            while True:
                status = request("jobs/" + jid)
                if status["status"] == "completed":
                    break
                if status["status"] not in ("queued", "running_base_inference") or time.perf_counter() - start > 300:
                    raise RuntimeError((status["status"], status.get("error_message")))
                time.sleep(0.1)
            result = request(f"jobs/{jid}/result")
            detected = time.perf_counter()
            query = request("composite/query", {"job_id": jid, "query_text": QUERY})
            queried = time.perf_counter()
        seconds.update(upload_and_preflight=uploaded-start, submit_and_recover_id=submitted-uploaded,
                       wait_and_read=detected-submitted, upload_through_result=detected-start,
                       spatial_query=queried-detected, upload_through_query=queried-start)
        for name, data in (("receipt", receipt), ("status", status), ("upload", upload)):
            save(output / (name + ".json"), data)
        save(work / "fresh_result.json", result)
        save(work / "fresh_query.json", query)

    require(stats["peak_child_rss_bytes"] > 0, "runner was not sampled")
    require(result["job_id"] == jid and result["upload_id"] == uid and result["source_image_sha256"] == S20_SHA256,
            "wrong job")
    require(result["technical_complete"] and not result["gt_loaded"] and result["mode"] == MODE, "wrong mode")
    counts = recount(result, *result["orig_wh"])
    summary = result["composite_metadata"]["yolo_summary"]
    require(summary["device"] == "cpu" and not summary["qwen3_participated"], "device mismatch")
    require(summary["source_image_sha256"] == S20_SHA256 and
            summary["weights_sha256"] == DEFAULT_FICS_R15_WEIGHTS_SHA256, "identity mismatch")
    require(summary["counts"]["official_fics6_025"] == sum(counts.values()) == result["kept_predictions_count"],
            "wrong total")
    require(len(result["calls"]) == summary["geometry"]["tile_count"] and
            all(c["cpu_predict_ms"] is not None and c["gpu_generate_ms"] is None for c in result["calls"]),
            "incomplete or mixed timing")
    verify_query(result, query)
    qid = query["query_id"]
    replay_start = time.perf_counter()
    with loopback(work) as request:
        jobs = request("jobs?upload_id=" + uid)["jobs"]
        require(len(jobs) == 1 and jobs[0]["job_id"] == jid, "lost job or duplicate submission")
        require(request(f"jobs/{jid}/result") == result, "result changed")
        latest = request(f"composite/query/{jid}")["query"]
        require(latest["query_id"] == qid and latest == request(f"composite/query/{jid}/{qid}"), "wrong history")
        verify_query(result, latest)
        replayed = time.perf_counter()
        job_json = request(f"jobs/{jid}/export/json", raw=True)
        require(json.loads(job_json) == result, "wrong job export")
        save(output / "detections.json", job_json)
        q_json = request(f"composite/query_export/{jid}/{qid}", raw=True)
        exported = json.loads(q_json)
        require(exported["query_id"] == qid and exported["weight_identity"]["weights_sha256"] ==
                DEFAULT_FICS_R15_WEIGHTS_SHA256, "query export identity")
        verify_query(result, exported)
        save(output / "left_resistors.json", q_json)
        for path, filename in [(f"jobs/{jid}/export/overlay_png", "detections.png"),
                               (f"composite/query_overlay/{jid}/{qid}", "left_resistors.png")]:
            png = request(path, raw=True)
            with Image.open(io.BytesIO(png)) as im:
                require(im.format == "PNG" and min(im.size) > 0, "invalid overlay")
                im.load()
            save(output / filename, png)
        seconds.update(new_service_and_restore=replayed-replay_start,
                       four_exports_and_validation=time.perf_counter()-replayed)

    job = work / "service" / "jobs" / jid
    raw_dir = job / "base_runs" / "composite_yolo"
    for path in (job / "plan.json", raw_dir / "yolo_run_summary.json", raw_dir / "yolo_raw_outputs_all.jsonl"):
        save(output / path.name, path.read_bytes())
    evidence = {
        "scope": "One real S20 development ROI, GT-free. Loopback HTTP, no browser or accuracy claim.",
        "recovery": "Discarded 202 body; new HTTP connection. Restarted service instance after completion, same process.",
        "resource_scope": "Upload through query only. Sampled summed process-tree RSS includes shared pages.",
        "platform": platform.platform(), "python": sys.version, "processor": platform.processor(),
        "job_id": jid, "query_id": qid, "source_sha256": S20_SHA256, "device": summary["device"],
        "weight_sha256": summary["weights_sha256"], "tiles": len(result["calls"]),
        "class_counts": counts, "total": sum(counts.values()), "left_resistors": query["predicted_count"],
        "seconds": {k: round(v, 4) for k, v in seconds.items()}, "memory": stats,
        "code_sha256": {name: digest((ROOT / name).read_bytes()) for name in (
            "scripts/benchmark_cpu_board.py", "scripts/run_composite_yolo_board.py", "scripts/fics_final_demo.py",
            "src/pcb_vlm/evaluation/composite_detector.py", "src/pcb_vlm/evaluation/final_demo_service.py")},
    }
    save(output / "benchmark.json", evidence)
    save(output / "sha256.json", {p.name: digest(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()})
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("image", "weights", "work", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(*(p.resolve() for p in (args.image, args.weights, args.work, args.output))),
                     ensure_ascii=False, indent=2))
