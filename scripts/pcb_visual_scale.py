"""Fixed-size visual scale diagnostic. Only pixels enter the descriptor."""
import numpy as np


def lag_features(crop):
    arr = np.asarray(crop, dtype=float)
    if arr.shape != (160, 160) or not np.isfinite(arr).all():
        raise ValueError("Expected 160 by 160 finite luminance values")
    values = []
    for lag in (1, 2, 4, 8, 16, 32, 64):
        dx = np.abs(arr[:, lag:] - arr[:, :-lag])
        dy = np.abs(arr[lag:] - arr[:-lag])
        values.append((dx.mean() + dy.mean()) / 2)
    return np.array(values[:-1]) / max(values[-1], 1e-9)


def train_scale(features, truth, groups):
    """One ridge fit with equal total family weights. Training indices only."""
    x, y, g = np.asarray(features, float), np.asarray(truth), np.asarray(groups)
    if x.shape != (len(y), 6) or g.shape != (len(y),) or not np.isfinite(x).all():
        raise ValueError("Mismatched split")
    _, inverse, number = np.unique(g, return_inverse=True, return_counts=True)
    if not len(y) or any(sorted(y[g == f]) != [-1] * (n//2) + [1] * (n//2)
           for f, n in zip(np.unique(g), number)):
        raise ValueError("Unbalanced scale labels")
    w = len(y) / (len(number) * number[inverse])
    mu = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mu)**2, axis=0, weights=w))
    inv = np.divide(1., scale, out=np.zeros_like(scale), where=scale > 1e-12)
    z = (x - mu) * inv
    coef = np.linalg.solve(z.T @ (w[:, None] * z) + np.eye(6), z.T @ (y * w))
    return mu, inv, coef


def predict_scale(features, fit):
    mu, inv, coef = fit
    return np.where(((features - mu) * inv) @ coef > 0, 1, -1)
