"""Fusion and geometry controls for an exposed six-class development sample."""
from collections import Counter

import numpy as np


def training_weights(y, groups, balance):
    """Keep n/6 total weight per class. Optionally temper large family cells."""
    y, groups = np.asarray(y), np.asarray(groups)
    if (y.ndim != 1 or y.shape != groups.shape or
            set(y) != set(range(6)) or not np.issubdtype(y.dtype, np.integer)):
        raise ValueError("Expected six supported class indices and one family per row")
    w = np.ones(len(y))
    if balance:
        cells = Counter(zip(y, groups))
        w = np.array([cells[c, g] ** -0.5 for c, g in zip(y, groups)])
    return (len(y) / 6) * w / np.bincount(y, weights=w)[y]


def _standardize(train, query):
    x = np.asarray(train, dtype=float)
    q = np.asarray(query, dtype=float)
    if x.ndim != 2 or q.ndim != 2 or q.shape[1] != x.shape[1]:
        raise ValueError("Incompatible tower dimensions")
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("Non-finite feature")
    center, sigma = x.mean(0), x.std(0)
    scale = np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > 1e-12)
    u, v = (x - center) * scale, (q - center) * scale
    offset = u.mean(0)

    def norm(z):
        z = z - offset
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    return norm(u), norm(v)


def classify(towers, labels, families, balance=False, permute=False):
    """towers is a list of (training, query) arrays with matching row IDs."""
    y = np.array(labels, copy=True)
    groups = np.asarray(families)
    if permute:
        rng = np.random.default_rng(2601)
        for group in np.unique(groups):
            y[groups == group] = rng.permutation(y[groups == group])
    w = training_weights(y, groups, balance)
    pairs = [_standardize(tr, qr) for tr, qr in towers]
    x, q = (np.concatenate(parts, axis=1) / np.sqrt(len(pairs)) for parts in zip(*pairs))
    target = np.eye(6)[y]
    mx, my = w @ x / w.sum(), w @ target / w.sum()
    u = (x - mx) * np.sqrt(w[:, None])
    v = (target - my) * np.sqrt(w[:, None])
    coef = u.T @ np.linalg.solve(u @ u.T + np.eye(len(w)), v)
    if np.max(np.abs(u.T @ (u @ coef - v) + coef)) > 1e-8:
        raise ArithmeticError("Failed ridge normal equations")
    return ((q - mx) @ coef + my).argmax(1)


def overlap(left, right):
    """Pairwise continuous IoU for boxes in the same image."""
    a, b = (np.asarray(t, dtype=float).reshape(-1, 4) for t in (left, right))
    for t in (a, b):
        if not np.isfinite(t).all() or np.any(t[:, 2:] <= t[:, :2]):
            raise ValueError("Invalid xyxy box")
    sides = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    inter = np.maximum(sides, 0).prod(2)
    ar, br = ((t[:, 2:] - t[:, :2]).prod(1) for t in (a, b))
    return inter / (ar[:, None] + br - inter)


def associate(boxes, donor):
    scores = overlap(boxes, donor)
    used, matched = set(), {}
    for _, i, j in sorted((-scores[i, j], int(i), int(j))
                          for i, j in zip(*np.where(scores >= .50))):
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched


def refine(boxes, arch_a, arch_b):
    """One board. Each architecture supplies three ranked lists of boxes."""
    if len(arch_a) != 3 or len(arch_b) != 3:
        raise ValueError("Expected three seeds per architecture")
    out = np.array(boxes, dtype=float, copy=True).reshape(-1, 4)
    maps = [associate(boxes, donor) for donor in [*arch_a, *arch_b]]
    for i, original in enumerate(boxes):
        medians = []
        for arch, links in [(arch_a, maps[:3]), (arch_b, maps[3:])]:
            votes = [donor[m[i]] for donor, m in zip(arch, links) if i in m]
            if votes:
                medians.append(np.median(votes, axis=0))
        if len(medians) == 2:
            out[i] = np.median([original, *medians], axis=0)
    return out, maps
