"""Rotation-consistent linear readout for frozen visual embeddings."""
import numpy as np


def rotation_scores(train, labels, query):
    """View-major arrays [views, instances, channels]. Each physical crop retains its mass."""
    train, query = np.asarray(train, float), np.asarray(query, float)
    y = np.asarray(labels)
    if (train.ndim != 3 or query.ndim != 3 or train.shape[2] != query.shape[2]
            or not len(train) or not len(query) or y.shape != (train.shape[1],)
            or not np.issubdtype(y.dtype, np.integer) or set(y) != set(range(6))
            or not np.isfinite(train).all() or not np.isfinite(query).all()):
        raise ValueError("Inconsistent views, features or classes")
    views, n, width = train.shape
    x, q = train.reshape(-1, width), query.reshape(-1, width)
    center, sigma = x.mean(0), x.std(0)
    scale = np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > 1e-12)
    offset = ((x - center) * scale).mean(0)

    def normalize(rows):
        a = (rows - center) * scale - offset
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    x, q = normalize(x), normalize(q)
    yy = np.tile(y, views)
    w = (n / (6 * views)) / np.bincount(yy[:n])[yy]
    target = np.eye(6)[yy]
    mx, my = w @ x / w.sum(), w @ target / w.sum()
    a = np.sqrt(w[:, None]) * (x - mx)
    b = np.sqrt(w[:, None]) * (target - my)
    coef = np.linalg.solve(a.T @ a + np.eye(width), a.T @ b)
    scores = (q - mx) @ coef + my
    return scores.reshape(len(query), query.shape[1], 6)
