"""Choose one complete image output from two frozen predictions without ground truth."""
import math


def evidence(rows):
    scores = [r['score'] for r in rows]
    if any(not 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid score")
    return math.fsum(scores) / len(scores) * math.log1p(len(scores)) if scores else 0.


def choose(base, zoom):
    """Exactly one arm. This heuristic does not provide calibrated probabilities."""
    return 'zoom' if evidence(zoom) > evidence(base) else 'base'
