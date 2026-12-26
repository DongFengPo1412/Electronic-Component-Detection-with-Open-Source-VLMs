"""Use auxiliary examples only as a fixed bank of similarity features."""
import numpy as np


def bank_features(target, auxiliary, labels):
    """Return 6 mean top-3 cosines. No labels or centering from target."""
    y = np.asarray(labels)
    x, z = np.asarray(target, float), np.asarray(auxiliary, float)
    if (x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or
            y.shape != (len(z),) or not np.isfinite(z).all() or
            not np.isfinite(x).all() or set(y) != set(range(6))):
        raise ValueError('Require finite features and six classes')

    def norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    sim = norm(x) @ norm(z).T
    if any(np.sum(y == k) < 3 for k in range(6)):
        raise ValueError('Every class needs at least three reference examples')
    return np.column_stack([
        np.partition(sim[:, y == k], -3, axis=1)[:, -3:].mean(axis=1)
        for k in range(6)
    ])
