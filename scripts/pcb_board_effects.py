"""Controlled scale routing and family-balanced PCB readout experiments."""
import math
from collections import Counter, defaultdict

import numpy as np


def select_scale(base, zoom):
    """Measure confidence-weighted length in the SAME source coordinate system."""
    def value(detections):
        total = []
        for row in detections:
            x, y, u, v = row["box"]
            s = row["score"]
            if not (u > x and v > y and math.isfinite((u-x)*(v-y)) and 0 <= s <= 1):
                raise ValueError("Invalid evidence")
            total.append(s*s*math.sqrt((u-x)*(v-y)))
        return math.fsum(total)
    return "zoom" if value(zoom) > value(base) else "base"


def balanced_fit(x, y, family, board, reference_n):
    """Six equal class totals. Within class, equal families then physical boards."""
    x, y = np.asarray(x, float), np.asarray(y)
    if (x.ndim != 2 or any(np.shape(t) != (len(x),) for t in [y, family, board])
            or not np.isfinite(x).all() or not np.issubdtype(y.dtype, np.integer)
            or set(y) != set(range(6)) or not 0 < reference_n <= len(x)):
        raise ValueError("Invalid training split")
    groups = defaultdict(set)
    boards = defaultdict(set)
    family_of = {}
    counts = Counter(zip(y, family, board))
    for c, f, b in counts:
        if family_of.setdefault(b, f) != f:
            raise ValueError("Split physical board")
        groups[c].add(f)
        boards[c, f].add(b)
    weights = np.array([reference_n/(6*len(groups[c])*len(boards[c,f])*counts[c,f,b])
                        for c,f,b in zip(y,family,board)])
    mean = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    inv = np.divide(1., std, out=np.zeros_like(std), where=std > 1e-12)
    features = normalize(x, mean, inv)
    labels = np.eye(6)[y]
    mx = np.average(features, axis=0, weights=weights)
    my = np.average(labels, axis=0, weights=weights)
    a, b = features.copy(), labels.copy()
    for ident in set(board):
        idx = np.asarray(board) == ident
        a[idx] -= np.average(features[idx], axis=0, weights=weights[idx])
        b[idx] -= np.average(labels[idx], axis=0, weights=weights[idx])
    reg = a.T @ (weights[:, None]*a) + np.eye(a.shape[1])
    beta = np.linalg.solve(reg, a.T @ (weights[:, None]*b))
    return mean, inv, beta, my - mx @ beta


def normalize(x, mean, inv):
    z = (x-mean)*inv
    return z/np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def classify(query, fit):
    mean, inv, beta, offset = fit
    return normalize(query, mean, inv) @ beta + offset
