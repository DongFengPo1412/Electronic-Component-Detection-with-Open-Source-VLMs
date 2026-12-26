"""Recalculate aggregate results from public counts without photos or model weights."""
import csv
from pathlib import Path

LABELS = ('capacitor', 'resistor', 'inductor', 'diode', 'transistor', 'ic')
RARE = LABELS[2:5]


def require(value, message):
    if not value:
        raise ValueError(message)


def audit(root):
    def read(file):
        with (root / (file + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def ix(rows, *key):
        out = {tuple(r[k] for k in key): r for r in rows}
        require(len(out) == len(rows), 'Duplicated rows')
        return out

    def total(rows, field):
        return sum(int(t[field]) for t in rows)

    def check_counts(r):
        g, h, b = (int(r[k]) for k in ('gt', 'hit', 'geo'))
        require(0 <= h <= g and 0 <= b <= g, 'Invalid match counts')
        if r.get('scope') == 'partial':
            require(not r['pred'], 'Partial data cannot define count error')
        else:
            require(h <= int(r['pred']), 'More class hits than predictions')

    routes = ix(read('routes'), 'mode', 'view')
    cells = ix(read('cells'), 'mode', 'view', 'method', 'label')
    require(len(routes) == 19 and len(cells) == 19*4*6, 'Missing views')
    methods = ('base', 'zoom', 'prior', 'length')
    for (mode, view), r in routes.items():
        require(r['scope'] == ('partial' if view == 'midi' else 'complete'), 'Scope error')
        for method in methods:
            arm = r[method]
            require(arm in ('base', 'zoom'), 'Invalid choice')
            for label in LABELS:
                u = cells[mode, view, method, label]
                v = cells[mode, view, arm, label]
                check_counts(u)
                require(u['scope'] == r['scope'] and u['arm'] == arm, 'Route mismatch')
                require(u['gt'] == cells[mode, view, 'base', label]['gt'], 'GT changed')
                require(all(u[k] == v[k] for k in ('hit', 'geo', 'pred')), 'Output mismatch')

    brief = ix(read('summary'), 'group', 'method', 'labels')
    require(len(brief) == 48, 'Incomplete summary')
    for key, rec in brief.items():
        group, method, subset = key
        mode = 'external' if group in ('front', 'known', 'no_flags') else group
        part = group == 'known'
        rows = [u for (m, v, j, l), u in cells.items() if m == mode and j == method
                and (subset == 'all' or l in RARE) and (u['scope'] == 'partial') == part
                and (group != 'no_flags' or v not in ('gps', 'midi'))]
        require(len({u['view'] for u in rows}) == int(rec['views']) > 0, 'Wrong units')
        for field in ('gt', 'hit', 'geo'):
            require(total(rows, field) == int(rec[field]), key)
        if part:
            require(not any(rec[k] for k in ('sae', 'f1', 'pred')), 'Partial metric')
            continue
        denom = total(rows, 'gt') + total(rows, 'pred')
        f1 = round(200 * total(rows, 'hit') / denom, 5) if denom else None
        require(total(rows, 'pred') == int(rec['pred']), key)
        require((float(rec['f1']) if rec['f1'] else None) == f1, key)
        require(sum(abs(int(u['gt']) - int(u['pred'])) for u in rows) == int(rec['sae']), key)

    given = ix(read('given'), 'view', 'label')
    fixed = ix(read('fixed'), 'view', 'method', 'label')
    require(len(given) == 42 and len(fixed) == 72, 'Wrong crop count')
    for (v, label), r in given.items():
        m = 'rear' if v == 'back' else 'external'
        ref = cells[m, v, 'prior', label]
        require(ref['gt'] == r['gt'] and ref['scope'] == r['scope'], 'Crop denominator')
        for field in ('correct', 'small'):
            require(0 <= int(r[field]) <= int(r['gt']), 'Invalid crop results')
        if r['scope'] == 'partial':
            continue
        base, alt = (fixed[v, j, label] for j in ('prior', 'readout'))
        for u in (base, alt):
            check_counts(u)
            require(u['gt'] == ref['gt'] and u['geo'] == ref['geo'], 'Box change')
        require(all(base[k] == ref[k] for k in ('hit', 'pred')), 'Fixed baseline')
    for v in {v for v, _, _ in fixed}:
        require(len({total([fixed[v, m, l] for l in LABELS], 'pred')
                     for m in ('prior', 'readout')}) == 1, 'Output count changed')
    sizes = ix(read('sizes'), 'method', 'size')
    for m in methods:
        rows = [sizes[m, k] for k in ('xs', 'mid', 'large')]
        for k in ('n', 'hit', 'geo'):
            require(total(rows, k) == int(brief['front', m, 'all']['gt' if k == 'n' else k]), k)

    groups = ix(read('families'), 'split', 'arm', 'family')
    cls = ix(read('byclass'), 'split', 'arm', 'label')
    stats = ix(read('oof'), 'split', 'arm')
    require(len(groups) == 28 and len(cls) == 24 and len(stats) == 4, 'Training folds')
    for (split, arm), r in stats.items():
        rows = [cls[split, arm, l] for l in LABELS]
        n = total(rows, 'gt')
        require(n == total(rows, 'pred') == (599 if split == 'original' else 2347), 'N')
        f = [200*int(t['hit'])/(int(t['gt'])+int(t['pred'])) for t in rows]
        for field, expected in [('micro', 100*total(rows, 'hit')/n), ('macro', sum(f)/6),
                                ('rare_macro', sum(f[2:5])/3), ('rare_gt', total(rows[2:5], 'gt')),
                                ('rare_hit', total(rows[2:5], 'hit')),
                                ('rare_fp', total(rows[2:5], 'pred')-total(rows[2:5], 'hit'))]:
            require(abs(float(r[field])-expected) < 1e-8, field)
        folds = [q for (s, k, _), q in groups.items() if (split, arm) == (s, k)]
        require(len(folds) == 7 and total(folds, 'n') == int(r['rare_gt']), 'Families')
        require(total(folds, 'correct') == int(r['rare_hit']), 'Family total')
        for q in folds:
            require(int(q['correct']) + int(q['without']) == int(r['rare_hit']), 'Omitted fold')
    dual = read('dual')
    require(len(dual) == 7 and total(dual, 'held') == 2347 and total(dual, 'different') == 0
            and max(float(q['maxerr']) for q in dual) < 1e-8, 'Second implementation')
    lags = ix(read('lags'), 'condition', 'family')
    for tag in ('standard', 'boxjpg', 'blur'):
        rows = [v for (t, _), v in lags.items() if t == tag]
        require(len(rows) == 7 and total(rows, 'n') == 184, 'Scale folds')
        for v in rows:
            a, b, n = (int(v[k]) for k in ('native', 'down', 'n'))
            require(0 <= min(a, b) <= max(a, b) <= n, 'Scale totals')
            require(abs((a+b)/(2*n)-float(v['balanced'])) < 1e-9, 'Scale score')
    return len(cells), len(brief)


if __name__ == '__main__':
    print('verified cells and summaries', audit(Path(__file__).resolve().parents[1]
                                              / 'docs/development/hardware'))
