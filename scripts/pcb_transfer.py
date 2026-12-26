"""Domain probes. Boxes use continuous pixel coordinates. No background precision on partial labels."""
import math
import re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np


def owner(xy, offsets, side=1024):
    """Pick one available tile covering the global center. Ties go right/down."""
    x, y = xy
    eligible = [(a, b) for a, b in offsets if a <= x < a + side and b <= y < b + side]
    if not eligible:
        raise ValueError("Center outside observed tiles")
    return min(eligible, key=lambda p: ((x - p[0] - side/2)**2 + (y - p[1] - side/2)**2,
                                        -p[0], -p[1]))


def in_core(box, offset, offsets, side=1024):
    a, b = offset
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= side and 0 <= y1 < y2 <= side):
        raise ValueError("Invalid local box")
    return owner((a + (x1+x2)/2, b + (y1+y2)/2), offsets, side) == offset


CODES = {'C': 'capacitor', 'R': 'resistor', 'D': 'diode'}


def iou(a, b):
    def area(x):
        return (x[2]-x[0])*(x[3]-x[1])
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return inter/(area(a)+area(b)-inter)


def parse(f):
    match = re.fullmatch(r'(\d+)__1024__(\d+)___(\d+)', Path(f).stem)
    if not match:
        raise ValueError(f)
    code, x, y = match.groups()
    return code, (int(x), int(y))


def global_box(b, ab):
    return [v+ab[i % 2] for i, v in enumerate(b)]


def gather(anns, preds):
    if set(anns) != set(preds):
        raise ValueError("Incomplete tile coverage")
    offsets = defaultdict(set)
    for f in anns:
        code, ab = parse(f)
        offsets[code].add(ab)
    if sum(map(len, offsets.values())) != len(anns):
        raise ValueError("Duplicate tile")
    gt, det, counts = defaultdict(list), defaultdict(list), Counter()
    for f, lines in anns.items():
        code, ab = parse(f)
        for j, line in enumerate(lines):
            row = line.split()
            if not row:
                continue
            if len(row) != 10 or row[-1] not in ('0', '2'):
                raise ValueError(line)
            kind = row[8]
            xs, ys = list(map(float, row[:8:2])), list(map(float, row[1:8:2]))
            b = [min(xs), min(ys), max(xs), max(ys)]
            if kind not in CODES:
                reason = 'other'
            elif row[9] != '0':
                reason = 'difficult'
            elif min(b) <= 0 or max(b) >= 1024:
                reason = 'boundary'
            elif not in_core(b, ab, offsets[code]):
                reason = 'other_tile'
            else:
                reason = 'kept'
                gt[code].append(dict(file=f, line=j, local=b, box=global_box(b, ab), label=CODES[kind]))
            counts[code, kind, reason] += 1
        for r in preds[f]['boxes']:
            if in_core(r['bbox'], ab, offsets[code]):
                det[code].append(dict(file=f, box=global_box(r['bbox'], ab), label=r['label'], score=r['score']))
    return gt, det, counts, offsets


def match(gt, det, requires_class=True):
    matched = {}
    for j in sorted(range(len(det)), key=lambda i: -det[i]['score']):
        pred = det[j]
        candidates = ((iou(t['box'], pred['box']), -i) for i, t in enumerate(gt)
                      if i not in matched and (not requires_class or t['label'] == pred['label']))
        overlap, neg = max(candidates, default=(0, 0))
        if overlap >= 0.5:
            matched[-neg] = (j, overlap)
    return matched


def semantic(arr, boxes):
    if arr.ndim != 2 or not set(np.unique(arr)).issubset({0, 1, 2, 3}):
        raise ValueError("Class mask required")
    h, w = arr.shape
    layers = {k: np.zeros_like(arr, bool) for k in ('ic', 'capacitor', 'any')}
    for r in boxes:
        x, y, u, v = r['bbox']
        x, y = max(0, math.floor(x)), max(0, math.floor(y))
        u, v = min(w, math.ceil(u)), min(h, math.ceil(v))
        if x >= u or y >= v:
            continue
        layers['any'][y:v, x:u] = True
        if r['label'] in ('ic', 'capacitor'):
            layers[r['label']][y:v, x:u] = True
    result = {}
    for label, idx in [('ic', 1), ('capacitor', 2)]:
        t, p = arr == idx, layers[label]
        result[label] = dict(gt=int(t.sum()), pred=int(p.sum()), inter=int((t & p).sum()),
                             union=int((t | p).sum()), any_box=int((t & layers['any']).sum()))
    return result
