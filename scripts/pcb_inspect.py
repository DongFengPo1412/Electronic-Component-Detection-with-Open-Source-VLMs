"""Run a fixed research checkpoint on a local board ROI. No GT or retraining."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent / "phase1_rounds" / "round107-110"))
import dslr_tiling_r69 as tiling

CHECKPOINT = "7a321f3ad1c1bbd0aadb40230018fc6d152f42675c9d050dc23d7797a1560cdd"
LABELS = tiling.CANONICAL_SIX


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load_model(path, config):
    if digest(path.read_bytes()) != CHECKPOINT:
        raise ValueError("Expected the archived P1 YOLO11s seed 42 checkpoint.")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    model = YOLO(str(path), task="detect", verbose=False)
    if tuple(model.names[k] for k in range(len(model.names))) != LABELS:
        raise ValueError("Unexpected model label order")
    return model


def inspect_board(model, path, folder):
    start = time.perf_counter()
    raw_image = path.read_bytes()
    with Image.open(io.BytesIO(raw_image)) as image:
        board = ImageOps.exif_transpose(image).convert("RGB")
    w, h = board.size
    specs, stride = tiling.generate_padded_tiles_768((0, 0, w, h))
    decoded = time.perf_counter()
    raw = {}
    for offset in range(0, len(specs), 8):
        batch = specs[offset:offset+8]
        images = [np.asarray(tiling.render_tile_image(board, spec))[:, :, ::-1].copy()
                  for spec in batch]
        results = model.predict(source=images, device="cpu", imgsz=768, iou=.5,
                                conf=.05, max_det=300, verbose=False, save=False)
        if len(results) != len(batch):
            raise RuntimeError("Partial detector response")
        for spec, result in zip(batch, results):
            items = []
            for x1, y1, x2, y2, s, c in result.boxes.data.tolist():
                if not (0 <= s <= 1 and int(c) == c and 0 <= c < len(LABELS)):
                    raise ValueError("Invalid raw result")
                items.append(dict(label=LABELS[int(c)], score=s,
                                  norm_box=[v/768*1000 for v in (x1, y1, x2, y2)]))
            raw[spec.tile_index] = items
    inferred = time.perf_counter()
    if len(raw) != len(specs):
        raise RuntimeError("Incomplete tile set")
    filtered = {idx: [r for r in boxes if r["score"] >= .25] for idx, boxes in raw.items()}
    stage = tiling.reconstruct_board_from_tile_preds(specs, filtered, iou_thresh=.50)
    boxes = stage["post_nms_boxes"]
    if any(not (0 <= b["bbox"][0] < b["bbox"][2] <= w
                and 0 <= b["bbox"][1] < b["bbox"][3] <= h) for b in boxes):
        raise ValueError("Unexpected box outside displayed image")
    summary = {c: sum(b["label"] == c for b in boxes) for c in LABELS}
    merged = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    output = dict(detector="P1 YOLO11s 42 / CPU", checkpoint=CHECKPOINT,
                  input_sha256=digest(raw_image), size=[w, h], tile_count=len(specs),
                  stride=stride, threshold=.25, nms_iou=.50, stages=stage["counts"],
                  counts=summary, boxes=boxes, elapsed_s=dict(
                      decode=decoded-start, tile_and_predict=inferred-decoded,
                      merge=merged-inferred, image_to_boxes=merged-start))
    (folder/"detections.json").write_text(json.dumps(output, indent=1), encoding="utf-8")
    (folder/"raw.json").write_text(json.dumps(raw), encoding="utf-8")
    with (folder/"boxes.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "score", "x1", "y1", "x2", "y2"])
        for i, box in enumerate(boxes, 1):
            writer.writerow([i, box["label"], box["score"], *box["bbox"]])
    board.save(folder/"board.jpg", quality=93, subsampling=0)
    write_page(folder)
    return output


def write_page(folder):
    """Package exactly one run, so copies cannot silently pick up neighboring files."""
    names = ("board.jpg", "boxes.csv", "detections.json", "raw.json")
    payload = {}
    for name in names:
        blob = (folder/name).read_bytes()
        payload[name] = [digest(blob), base64.b64encode(blob).decode("ascii")]
    template = Path(__file__).with_name("pcb_inspect.html").read_text(encoding="utf-8-sig")
    if template.count("__BUNDLE__") != 1:
        raise ValueError("Unexpected board viewer template")
    with (folder/"index.html").open("x", encoding="utf-8") as page:
        page.write(template.replace("__BUNDLE__", json.dumps(payload)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path, help="Private cache")
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.config.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = load_model(args.weights, args.config)
    summary = {"init_s": time.perf_counter()-start, "images": []}
    for i, path in enumerate(args.images, 1):
        before = time.perf_counter()
        name = f"board_{i:02}"
        folder = args.output/name
        row = inspect_board(model, path, folder)
        summary["images"].append(dict(folder=name, input_sha256=row["input_sha256"],
                                      result=digest((folder/"detections.json").read_bytes()),
                                      seconds_including_export=time.perf_counter()-before))
        print(name, row["counts"], row["elapsed_s"], flush=True)
    (args.output/"manifest.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
