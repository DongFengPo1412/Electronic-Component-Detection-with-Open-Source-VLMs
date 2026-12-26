"""Readout with fixed penalty; cannot access dev labels. Six classes, weighted intercept."""
import numpy as np

def transform(x, mean):
    v = np.asarray(x, dtype=np.float64) - mean
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

def train_head(x, labels):
    ids = np.asarray(labels, dtype=int)
    assert sorted(set(ids)) == list(range(6)) and len(ids) == len(x)
    mean = x.mean(axis=0,dtype=np.float64)
    u = transform(x, mean)
    weight = len(x) / (6*np.bincount(ids)[ids])
    y = np.eye(6)[ids]
    mu = weight @ u / weight.sum()
    my = weight @ y / weight.sum()
    u0 = (u - mu)*np.sqrt(weight[:,None])
    y0 = (y - my)*np.sqrt(weight[:,None])
    gram = u0 @ u0.T
    coef = u0.T @ np.linalg.solve(gram + np.eye(len(gram)), y0)
    bias = my - mu @ coef
    assert np.max(np.abs(u0.T @ (u0 @ coef-y0) + coef)) < 1e-8
    return dict(mean=mean, coef=coef, bias=bias)

def classify(x, head):
    score = transform(x, head['mean']) @ head['coef'] + head['bias']
    assert np.isfinite(score).all()
    return score.argmax(axis=1)


def training_scale(x):
    """Optional sensitivity analysis: fit on the training partition only."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=0)
    sigma = x.std(axis=0)
    return mu, np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > 1e-12)
