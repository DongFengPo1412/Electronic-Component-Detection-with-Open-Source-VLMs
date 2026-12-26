"""Detect exact authorized RGB crops even after a small border was added."""
import hashlib
from collections import defaultdict


def identity(image):
    if image.mode != "RGB":
        raise ValueError("RGB required")
    return hashlib.sha256(str(image.size).encode("ascii") + image.tobytes()).hexdigest()


def check_source(reference_rows, incoming, max_border=8):
    """Return every exact conflict. A clean result alone does not prove independence."""
    if not isinstance(max_border, int) or max_border < 0:
        raise ValueError("Invalid boundary")
    index = defaultdict(list)
    for role, uid, sha in reference_rows:
        index[sha].append((role, uid))
    for name, image in incoming:
        width, height = image.size
        for delta in range(min(max_border, (min(image.size)-1)//2)+1):
            cut = image.crop((delta, delta, width-delta, height-delta)) if delta else image
            for role, uid in index.get(identity(cut), []):
                yield name, delta, role, uid
