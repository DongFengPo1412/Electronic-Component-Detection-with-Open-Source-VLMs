"""AP101 on saved PCB boxes. No score extrapolation, crowd logic or per-image cap."""
from collections import defaultdict
from math import isfinite
import argparse
import json
from pathlib import Path


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return w*h / (area - w*h)


def valid(box):
    return (len(box) == 4 and all(isfinite(x) for x in box)
            and box[0] < box[2] and box[1] < box[3])


def curve(ranked, total, threshold):
    """A true positive at rank k contributes precision through its recall bin."""
    used = set()
    bins = [0.] * 101
    for k, (_, edges) in enumerate(ranked, 1):
        for iou, identity in edges:
            if iou < threshold:
                break
            if identity not in used:
                used.add(identity)
                bin_id = len(used)*100 // total
                bins[bin_id] = max(bins[bin_id], len(used)/k)
                break
    for i in range(99, -1, -1):
        bins[i] = max(bins[i], bins[i+1])
    return (sum(bins)/101 if total else None, len(used), len(ranked), total)


def evaluate(pred, truth, labels, boards):
    """Use supplied board order, stable within-board order and first GT on IoU ties."""
    if (set(pred) != set(truth) or set(pred) != set(boards)
            or len(set(boards)) != len(boards) or len(set(labels)) != len(labels)):
        raise ValueError("Inconsistent or duplicate board/label keys")
    by_class = {c: [] for c in labels}
    counts = defaultdict(int)
    for sid in boards:
        gt = defaultdict(list)
        for i, item in enumerate(truth[sid]):
            c = item["label"]
            if c not in by_class or not valid(item["bbox"]):
                raise ValueError("Invalid truth")
            gt[c].append((i, item["bbox"]))
            counts[c] += 1
        for item in pred[sid]:
            c, s, box = item["label"], item["score"], item["bbox"]
            if c not in by_class or not 0 <= s <= 1 or not valid(box):
                raise ValueError("Invalid prediction")
            edges = []
            for i, target in gt[c]:
                value = overlap(box, target)
                if value >= .5:
                    edges.append((value, (sid, i)))
            edges.sort(key=lambda e: -e[0])
            by_class[c].append((s, edges))
    result = {}
    for c, values in by_class.items():
        values.sort(key=lambda v: -v[0])
        result[c] = {i: curve(values, counts[c], i/100) for i in range(50, 96, 5)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path,
                        help="JSON with keys pred, truth, labels, boards")
    args = parser.parse_args()
    obj = json.loads(args.data.read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(**obj), indent=2, allow_nan=False))
