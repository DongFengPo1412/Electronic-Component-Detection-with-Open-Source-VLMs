"""One-way rare class support on previously linked detector outputs."""
from collections import Counter


def independent_votes(labels, decisions, rare):
    """Per-board, six aligned vote lists. Missing matches are None. Never displace existing rare votes."""
    if len(decisions) != 6 or any(len(r) != len(labels) for r in decisions):
        raise ValueError("Two architectures, three seeds each")
    out = list(labels)
    for i, label in enumerate(labels):
        if label in rare:
            continue
        agreed = set()
        for group in [decisions[:3], decisions[3:]]:
            counts = Counter(x[i] for x in group if x[i] is not None)
            agreed.update(k for k, n in counts.items() if n >= 2)
        if len(agreed) == 1 and agreed.issubset(rare):
            out[i] = agreed.pop()
    return out
