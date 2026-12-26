"""Fixed-proposal PCB relabeling. No access to evaluation targets at inference."""
from collections import Counter
import numpy as np

LABELS = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "connector")
RARE = set(LABELS[2:5])
TASKS = (("diode","resistor"), ("transistor","ic"), ("transistor","diode"), ("inductor","other"))


def mine(rows, bank, train):
    # Only the 212 earlier positives have mining vectors. No test example
    # may compete for a neighbor or affect the endpoint weights.
    keep = sorted(i for i in train if i < len(bank))
    scores = bank[keep] @ bank[keep].T
    edges = []
    for i, a in enumerate(keep):
        for first, second in TASKS:
            if rows[a]["label"] != first:
                continue
            choices = [j for j, b in enumerate(keep)
                       if rows[b]["source"] != rows[a]["source"] and
                       rows[b]["label"] != first and
                       (second == "other" or rows[b]["label"] == second)]
            if choices:
                b = keep[max(choices, key=lambda j: scores[i,j])]
                edges.append((a,b))
    return edges


def matrix(x, y, weight, pairs, reg=.25):
    """Dual weighted ridge, with an additional squared residual for each difference."""
    if reg <= 0 or np.any(np.asarray(weight) <= 0):
        raise ValueError("positive weights and regularizer required")
    x = np.asarray(x, dtype=np.float64)
    a = np.diag(np.asarray(weight, dtype=np.float64))
    for i, j, strength in pairs:
        if i == j or strength <= 0:
            raise ValueError("invalid edge")
        a[i,i] += strength
        a[j,j] += strength
        a[i,j] -= strength
        a[j,i] -= strength
    lhs = x @ x.T + reg * np.linalg.inv(a)
    return x.T @ np.linalg.solve(lhs, y)


def normalize(u):
    return u / np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1e-10)


def fit(features, rows, train, edges, arm):
    if arm not in ("U","N","H"):
        raise ValueError(arm)
    ids = sorted(i for i in train if arm != "U" or rows[i]["label"] != "connector")
    if any(a not in train or b not in train for a,b in edges):
        raise ValueError("edge outside training fold")
    lookup = {idx:i for i,idx in enumerate(ids)}
    x = np.asarray(features[ids],dtype=np.float64)
    center = x.mean(axis=0)
    x = normalize(x-center)
    y = np.array([LABELS.index(rows[i]["label"]) for i in ids])
    if len(set(y)) != (6 if arm=="U" else 7):
        raise ValueError("incomplete training classes")
    weight = np.bincount(y)[y] ** (-.5)
    weight /= weight.mean()
    freq = Counter(i for edge in edges for i in edge)
    pairs = [(lookup[a],lookup[b],1/max(freq[a],freq[b])) for a,b in edges] if arm=="H" else []
    target = np.eye(6 if arm=="U" else 7)[y]
    heads = np.stack([matrix(x[:,v],target,weight,pairs) for v in range(2)])
    return center, heads


def predict(bundle, features):
    center, heads = bundle
    return np.einsum("ivd,vdc->ivc", normalize(features-center), heads)


def act(label, score, votes):
    """Only remove or relabel. Keep confidence, position and sequence unchanged."""
    if label not in LABELS[:6] or not .25 <= score <= 1 or not np.isfinite(votes).all():
        raise ValueError("invalid proposal or scores")
    ids = np.argmax(votes,axis=1)
    if len(ids) != 2 or ids[0] != ids[1]:
        return label
    ordered = np.sort(votes, axis=1)
    gap = (ordered[:,-1]-ordered[:,-2]).min()
    candidate = LABELS[ids[0]]
    if gap < .15 or score >= .8:
        return label
    if candidate == "connector":
        return None
    if label == "capacitor" or candidate == "capacitor":
        return label
    if label in RARE or candidate in RARE:
        return candidate
    return label
