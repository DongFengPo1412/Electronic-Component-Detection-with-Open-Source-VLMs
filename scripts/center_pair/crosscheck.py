"""Antigravity CLI, independent implementation from a written metric specification."""
from collections import Counter
import math

CLASSES = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic")
CLASS_SET, RARE_SET = frozenset(CLASSES), frozenset(("diode", "inductor", "transistor"))
Box = tuple[float, float, float, float]

def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return (2.0 * tp) / d if d > 0 else 0.0

def _parse_items(items: object) -> list[tuple[str, Box]]:
    if not isinstance(items, (list, tuple)):
        raise ValueError("Annotations must be a sequence")
    parsed: list[tuple[str, Box]] = []
    for item in items:
        if not isinstance(item, dict) or "label" not in item or "bbox" not in item:
            raise ValueError("Invalid annotation entry")
        label, bbox = item["label"], item["bbox"]
        if not isinstance(label, str) or label not in CLASS_SET:
            raise ValueError(f"Unknown class label: {label!r}")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("Invalid bbox length")
        if any(isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) for c in bbox):
            raise ValueError("Invalid bbox coordinate")
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x1 < 0.0 or y1 < 0.0 or x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bbox geometry")
        parsed.append((label, (x1, y1, x2, y2)))
    return parsed

def _iou(a: Box, b: Box) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0

def _match_typed(p_lbls: list[str], g_lbls: list[str], ious: list[list[float]], thr: float) -> list[list[int]]:
    used, pairs = [False] * len(g_lbls), []
    for p_idx, p_lbl in enumerate(p_lbls):
        best_g, best_ov, row = -1, -1.0, ious[p_idx]
        for g_idx, g_lbl in enumerate(g_lbls):
            if not used[g_idx] and g_lbl == p_lbl and row[g_idx] >= thr and row[g_idx] > best_ov:
                best_ov, best_g = row[g_idx], g_idx
        if best_g != -1:
            used[best_g] = True
            pairs.append([p_idx, best_g])
    return pairs

def _max_bipartite(adj: list[list[int]], n_gt: int) -> int:
    match_g, matched = [-1] * n_gt, 0
    for p_idx in range(len(adj)):
        seen, stack = [False] * n_gt, [(p_idx, 0)]
        while stack:
            u, idx = stack.pop()
            if idx < len(adj[u]):
                stack.append((u, idx + 1))
                g = adj[u][idx]
                if not seen[g]:
                    seen[g] = True
                    if match_g[g] == -1:
                        for node, next_i in stack:
                            match_g[adj[node][next_i - 1]] = node
                        matched += 1
                        break
                    stack.append((match_g[g], 0))
    return matched

def audit(gt: dict, pred: dict, groups: dict) -> dict:
    if not isinstance(gt, dict) or not isinstance(pred, dict) or not isinstance(groups, dict):
        raise ValueError("gt, pred, and groups must be dicts")
    if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip() for k, v in groups.items()):
        raise ValueError("Invalid groups mapping")
    if any(not isinstance(b, str) or b not in gt for b in pred):
        raise ValueError("Unknown board in pred")
    boards_out, fam_stats = {}, {}
    cls_tp, cls_fp, cls_fn = Counter(), Counter(), Counter()
    abs_err_sum, exact_pos, total_cap = 0, 0, 0
    for board, gt_raw in gt.items():
        if not isinstance(board, str) or not board.strip() or board not in groups:
            raise ValueError(f"Invalid or ungrouped board: {board!r}")
        gts, preds = _parse_items(gt_raw), _parse_items(pred.get(board, []))
        g_lbls, p_lbls = [x[0] for x in gts], [x[0] for x in preds]
        ious = [[_iou(p_b, g_b) for _, g_b in gts] for _, p_b in preds]
        pairs50, pairs75 = _match_typed(p_lbls, g_lbls, ious, 0.50), _match_typed(p_lbls, g_lbls, ious, 0.75)
        cap = _max_bipartite([[g_i for g_i, ov in enumerate(r) if ov >= 0.50] for r in ious], len(gts))
        boards_out[board] = {"pairs50": pairs50, "pairs75": pairs75, "capacity": cap}
        total_cap += cap
        g_cnt, p_cnt = Counter(g_lbls), Counter(p_lbls)
        m_cnt = Counter(p_lbls[p_i] for p_i, _ in pairs50)
        for c in CLASSES:
            cls_tp[c] += m_cnt[c]
            cls_fp[c] += p_cnt[c] - m_cnt[c]
            cls_fn[c] += g_cnt[c] - m_cnt[c]
            abs_err_sum += abs(p_cnt[c] - g_cnt[c])
            exact_pos += int(g_cnt[c] > 0 and p_cnt[c] == g_cnt[c])
        st = fam_stats.setdefault(groups[board], [0, 0, 0])
        st[0], st[1], st[2] = st[0] + len(pairs50), st[1] + len(preds) - len(pairs50), st[2] + len(gts) - len(pairs50)
    tp, fp, fn = sum(cls_tp.values()), sum(cls_fp.values()), sum(cls_fn.values())
    fams = sorted(fam_stats)
    summary = {
        "tp": tp, "fp": fp, "fn": fn, "f1": _f1(tp, fp, fn),
        "macro": sum(_f1(cls_tp[c], cls_fp[c], cls_fn[c]) for c in CLASSES) / 6.0,
        "mae": abs_err_sum / (len(gt) * 6.0) if gt else 0.0,
        "exact_positive": exact_pos, "capacity": total_cap, "rare_tp": sum(cls_tp[c] for c in RARE_SET),
    }
    return {
        "boards": boards_out, "summary": summary,
        "families": {f: _f1(*fam_stats[f]) for f in fams},
        "omit": {f: _f1(tp - fam_stats[f][0], fp - fam_stats[f][1], fn - fam_stats[f][2]) for f in fams},
    }
