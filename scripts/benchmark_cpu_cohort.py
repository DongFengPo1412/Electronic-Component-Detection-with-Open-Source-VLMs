"""CPU development cohort companion. Run the five non-S20 pinned ROIs once.

python scripts/benchmark_cpu_cohort.py --images DIR --weights FILE
    --work NEW_PRIVATE_CACHE_DIR --output NEW_PRIVATE_EVIDENCE_DIR

Same real HTTP service and default R15 detector as benchmark_cpu_board.py.
No ground truth, repeat recovery probes, retries or acceptance score.
"""
import argparse
import json
import os
from pathlib import Path
import time

from benchmark_cpu_board import (
    DEFAULT_FICS_R15_WEIGHTS_SHA256, MODE, ROOT, digest, loopback,
    measure_memory, recount, require, save,
)

PINNED = {
    "s1": "808a0f40cfc466d6854ed25a5c9a456c0ce0d9a3de97a2782f3269fc01a4ebf2",
    "s2": "af6466118457b2b243264fd367a5ae63514012ef26f950fd1a23beb6d76233e7",
    "s3": "7286cd80e8e2bcf2de212c02915c6d775025b1b3ead1308bb558a7c40380ea04",
    "s4": "d45c6ed9ebed9cb8e8f38373c2c7aeb2751a787eea2f546b49f7cce2127a4073",
    "s30": "45ad348a69eca9200c44cf4cc2d629ca1adb204a7de78c716489ff7d0f90d022",
}


def run_one(name, image, work, output):
    raw = image.read_bytes()
    sha = PINNED[name]
    require(digest(raw) == sha, "image changed after pinning")
    output.mkdir()
    stats = {}
    with loopback(work) as request:
        with measure_memory(stats):
            start = time.perf_counter()
            upload = request("upload", raw, {"X-Filename": image.name})
            uploaded = time.perf_counter()
            require(upload["source_image_sha256"] == sha, "wrong upload")
            uid = upload["upload_id"]
            jid = request("jobs", {"upload_id": uid, "model_key": "yolo11n_composite",
                                  "mode": MODE}, status=202)["job_id"]
            submitted = time.perf_counter()
            while True:
                status = request(f"jobs/{jid}")
                if status["status"] == "completed":
                    break
                if status["status"] not in ("queued", "running_base_inference") or time.perf_counter() - start > 300:
                    raise RuntimeError((status["status"], status.get("error_message")))
                time.sleep(0.1)
            result = request(f"jobs/{jid}/result")
            done = time.perf_counter()
        exported = request(f"jobs/{jid}/export/json", raw=True)
        save(output / "detections.json", exported)
        save(output / "status.json", status)
        save(output / "upload.json", upload)
        require(json.loads(exported) == result, "export mismatch")

    job = work / "service" / "jobs" / jid
    runner = job / "base_runs" / "composite_yolo"
    for path in (job / "plan.json", runner / "yolo_run_summary.json", runner / "yolo_raw_outputs_all.jsonl"):
        save(output / path.name, path.read_bytes())
    summary = result["composite_metadata"]["yolo_summary"]
    require(summary["device"] == "cpu" and not summary["qwen3_participated"] and
            summary["weights_sha256"] == DEFAULT_FICS_R15_WEIGHTS_SHA256, "runner identity")
    require(sha == summary["source_image_sha256"] == result["source_image_sha256"] and
            result["job_id"] == jid and result["upload_id"] == uid, "board identity")
    require(result["technical_complete"] and not result["gt_loaded"] and result["mode"] == MODE, "wrong mode")
    require(len(result["calls"]) == summary["geometry"]["tile_count"] and
            all(c["cpu_predict_ms"] is not None and c["gpu_generate_ms"] is None for c in result["calls"]),
            "incomplete or mixed timing")
    counts = recount(result, *result["orig_wh"])
    require(summary["counts"]["official_fics6_025"] == sum(counts.values()) == result["kept_predictions_count"],
            "wrong total")
    record = {"board": name, "job_id": jid, "source_sha256": sha, "device": summary["device"],
              "weight_sha256": summary["weights_sha256"], "tiles": len(result["calls"]),
              "class_counts": counts, "total": sum(counts.values()), "memory": stats,
              "seconds": {"upload_and_preflight": round(uploaded-start, 4), "submit": round(submitted-uploaded, 4),
                          "wait_and_read": round(done-submitted, 4), "upload_through_result": round(done-start, 4)}}
    save(output / "benchmark.json", record)
    save(output / "sha256.json", {p.name: digest(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()})
    print(json.dumps(record), flush=True)


def run(images, weights, work, output):
    paths = {key: images / (key + "_front.png") for key in PINNED}
    require(all(digest(p.read_bytes()) == PINNED[key] for key, p in paths.items()), "invalid cohort")
    require(digest(weights.read_bytes()) == DEFAULT_FICS_R15_WEIGHTS_SHA256, "wrong weights")
    work.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_CONFIG_DIR=str(work / "yolo"),
                      YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    save(work / "runtime.json", {"composite_yolo_device": "cpu", "models": {
        "yolo11n_fics_r15": {"local_dir": str(weights), "overlay_dir": str(work / "no_overlay")}}})
    save(output / "preflight.json", {"scope": "development engineering only; no GT", "images": PINNED,
         "weights": DEFAULT_FICS_R15_WEIGHTS_SHA256, "mode": MODE, "device": "cpu",
         "code_sha256": {name: digest((ROOT / name).read_bytes()) for name in (
             "scripts/benchmark_cpu_board.py", "scripts/benchmark_cpu_cohort.py",
             "scripts/run_composite_yolo_board.py", "scripts/fics_final_demo.py",
             "src/pcb_vlm/evaluation/composite_detector.py", "src/pcb_vlm/evaluation/final_demo_service.py")}})
    for key, path in paths.items():
        run_one(key, path, work, output / key.upper())
    save(output / "sha256.json", {p.relative_to(output).as_posix(): digest(p.read_bytes())
                                  for p in sorted(output.rglob("*")) if p.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("images", "weights", "work", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    run(*(p.resolve() for p in (args.images, args.weights, args.work, args.output)))
