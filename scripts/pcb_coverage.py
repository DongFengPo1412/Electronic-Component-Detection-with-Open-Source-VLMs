"""Class-balanced linear and nearest-centroid readouts. No external fit or calibration."""
import numpy as np


def readout(train, labels, query, reference_n, prototype=False):
    x, q = np.asarray(train, float), np.asarray(query, float)
    y = np.asarray(labels)
    if (x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1]
            or y.shape != (len(x),) or set(y) != set(range(6))
            or not np.issubdtype(y.dtype, np.integer)
            or not 0 < reference_n <= len(x)
            or not np.isfinite(x).all() or not np.isfinite(q).all()):
        raise ValueError("Need finite arrays, six classes and compatible sample counts")
    mu, sd = x.mean(0), x.std(0)
    inv = np.divide(1., sd, out=np.zeros_like(sd), where=sd > 1e-12)
    z = (x-mu)*inv
    center = z.mean(0)

    def unit(rows):
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)

    x, q = unit(z-center), unit((q-mu)*inv-center)
    if prototype:
        centers = np.stack([x[y == i].mean(0) for i in range(6)])
        return q @ unit(centers).T
    w = reference_n / (6 * np.bincount(y)[y])
    t = np.eye(6)[y]
    mx, my = w @ x / w.sum(), w @ t / w.sum()
    a = (x-mx)*np.sqrt(w[:, None])
    b = (t-my)*np.sqrt(w[:, None])
    coef = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ b)
    if np.max(np.abs(a.T @ (a @ coef-b) + coef)) > 1e-8:
        raise ArithmeticError("Ridge fit residual")
    return (q-mx) @ coef + my
