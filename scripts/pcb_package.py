"""Conservative proposal union and source-aware class-balanced ridge."""
import math

import numpy as np


def supplement(base, zoom, scale):
    """Return indices to append, keeping the original coordinates and scores."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale must map source pixels to input pixels')

    def rectangle(item):
        x, y, r, b = item['box']
        if not all(map(math.isfinite, (x, y, r, b))) or x >= r or y >= b:
            raise ValueError('Expected finite xyxy boxes with positive area')
        return x, y, r, b, (r - x) * (b - y)

    picked = []
    fixed = [rectangle(row) for row in base]
    for i, row in enumerate(zoom):
        x, y, r, b, a = rectangle(row)
        if not 0 <= row['score'] <= 1:
            raise ValueError('Invalid score')
        if row['score'] < .5 or max(r-x, b-y)*scale > 32:
            continue
        for l, t, u, v, area in fixed:
            overlap = max(0, min(r, u)-max(x, l)) * max(0, min(b, v)-max(y, t))
            if overlap / min(a, area) >= .30:
                break
        else:
            picked.append(i)
    return picked


def balanced(train, labels, sources, query, mass=599):
    """Each class receives equal mass. Within class split mass across sources."""
    x, q = np.asarray(train, float), np.asarray(query, float)
    y, s = np.asarray(labels), np.asarray(sources)
    if (x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1]
            or y.shape != (len(x),) or s.shape != y.shape or not np.isfinite(x).all()
            or not np.isfinite(q).all() or not math.isfinite(mass) or mass <= 0
            or not np.issubdtype(y.dtype, np.integer) or set(y) != set(range(6))):
        raise ValueError('Invalid features, labels, source groups or total mass')
    weights = np.empty(len(x))
    for k in range(6):
        _, inv, counts = np.unique(s[y == k], return_inverse=True, return_counts=True)
        weights[y == k] = mass / (6 * len(counts) * counts[inv])
    mu = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.average((x-mu)**2, axis=0, weights=weights))

    def unit(raw):
        z = np.divide(raw-mu, sd, out=np.zeros_like(raw), where=sd > 1e-12)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        return np.divide(z, norms, out=np.zeros_like(z), where=norms > 1e-12)

    design = np.column_stack([unit(x), np.ones(len(x))])
    gram = (design.T * weights) @ design
    gram[:-1, :-1] += np.eye(x.shape[1])
    beta = np.linalg.solve(gram, (design.T * weights) @ np.eye(6)[y])
    return unit(q) @ beta[:-1] + beta[-1]
