"""Local, CPU-only paired image review. Reports candidate areas, never a safety verdict."""
import argparse
from pathlib import Path
import json
import math

import cv2 as cv
import numpy as np


def load(path):
    image = cv.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def _registration(ref, sample):
    detector = cv.ORB_create(nfeatures=3500)
    ka, da = detector.detectAndCompute(sample, None)
    kb, db = detector.detectAndCompute(ref, None)
    if da is None or db is None or min(len(ka), len(kb)) < 20:
        return None, {"reason": "too_few_features"}
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [a for a, b in pairs if a.distance < .72*b.distance]
    info = {"pairs": len(good)}
    if len(good) < 20:
        return None, dict(info, reason="too_few_pairs")
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    m, mask = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC, ransacReprojThreshold=2.)
    if m is None:
        return None, dict(info, reason="fit_failed")
    keep = mask.ravel() != 0
    scale = math.hypot(m[0, 0], m[1, 0])
    area = cv.contourArea(cv.convexHull(b[keep])) / ref.size
    info.update(inliers=int(keep.sum()), coverage=area, scale=scale)
    if (keep.sum() < 20 or keep.mean() < .5 or area < .08
            or not .9 <= scale <= 1.1):
        return None, dict(info, reason="unreliable_fit")
    return m, info


def compare(reference, sample, *, register=True):
    """Both inputs BGR uint8, same size. Boxes use half-open reference pixels."""
    if reference.shape != sample.shape:
        return {"status": "abstain", "reason": "dimension_mismatch"}
    if (reference.ndim != 3 or reference.shape[2] != 3 or reference.dtype != np.uint8
            or sample.dtype != np.uint8):
        raise ValueError("Expected 8-bit BGR input")
    oh, ow = reference.shape[:2]
    if min(oh, ow) < 128:
        return {"status": "abstain", "reason": "too_small"}
    ratio = min(1., 1600/max(oh, ow))
    w, h = round(ow*ratio), round(oh*ratio)
    a, b = [cv.resize(im, (w, h), interpolation=cv.INTER_AREA) for im in (reference, sample)]
    gray = [cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in (a, b)]
    m, info = _registration(*gray) if register else (np.eye(2, 3), {"mode": "unaligned_control"})
    if m is None:
        return dict(info, status="abstain")
    warped = cv.warpAffine(b, m, (w, h))
    valid = cv.warpAffine(np.ones((h, w), np.uint8), m, (w, h))
    valid = cv.erode(valid, np.ones((17, 17), np.uint8), borderValue=0, borderType=cv.BORDER_CONSTANT)
    if valid.mean() < .80:
        return dict(info, status="abstain", reason="insufficient_overlap")
    def soften(x):
        return cv.GaussianBlur(x, (5, 5), 1.2).astype(np.int16)
    delta = soften(warped) - soften(a)
    offset = np.median(delta[::5, ::5][valid[::5, ::5] != 0], axis=0).astype(np.int16)
    signal = np.max(np.abs(delta-offset), axis=2)
    active = ((signal >= 38) & (valid != 0)).astype(np.uint8)
    info.update(overlap=float(valid.mean()), active=float(active.sum()/valid.sum()),
                sample_to_reference_1600=m.tolist(), working_size=[w, h])
    if info["active"] > .12:
        return dict(info, status="abstain", reason="widespread_difference")
    mask = cv.morphologyEx(active, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    stats = cv.connectedComponentsWithStats(mask, 8)[2]
    boxes = []
    for x, y, dx, dy, count in stats[1:].tolist():
        if count >= 24:
            boxes.append([math.floor(x*ow/w), math.floor(y*oh/h),
                          math.ceil((x+dx)*ow/w), math.ceil((y+dy)*oh/h)])
    return dict(info, status="review", boxes=boxes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    first, second = load(args.reference), load(args.sample)
    data = compare(first, second)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"result.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    for x, y, x2, y2 in data.get("boxes", []):
        cv.rectangle(first, (x, y), (x2-1, y2-1), (0, 40, 255), 3)
    if data["status"] == "review":
        (folder/"review.png").write_bytes(cv.imencode(".png", first)[1].tobytes())
    print(data["status"], data.get("reason", ""), len(data.get("boxes", [])))
