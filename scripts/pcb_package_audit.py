"""Reconstruct micro counts by panel from per-design/per-class counts. Standard library."""
import csv
from pathlib import Path
from collections import defaultdict

LABELS = {'capacitor', 'resistor', 'inductor', 'diode', 'transistor', 'ic'}
RARE = {'inductor', 'diode', 'transistor'}
FIELDS = 'gt pred hit geo small small_hit small_geo'.split()
COUNTS = FIELDS + ['rare_gt', 'rare_hit', 'rare_geo', 'sae', 'f1']
EXPECTED = {'new': (3, 90, 21, 82), 'previous': (5, 137, 10, 97),
            'native': (6, 583, 44, 0), 'down': (6, 583, 44, 509),
            'internal': (7, 2347, 172, 0)}


def records(folder, name):
    with (folder / (name + '.csv')).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            for k in FIELDS:
                if k in row:
                    row[k] = int(row[k])
            yield row


def aggregate(rows, cls=False):
    groups, expected = defaultdict(dict), {}
    for r in rows:
        panel = r['panel']
        key = (panel, r['method'], 'given') if cls else (panel, r['arm'], r['view'])
        entry = (r['design'], r['label'])
        if panel not in EXPECTED or entry in groups[key] or r['label'] not in LABELS:
            raise ValueError((key, entry))
        g, p, h = r['gt'], r['pred'], r['hit']
        if not 0 <= h <= min(g, p):
            raise ValueError('Inconsistent detections')
        if not cls:
            for k in ('hit', 'geo'):
                if not (0 <= r['small_'+k] <= min(r['small'], r[k])
                        and r[k] - r['small_'+k] <= g - r['small'] and r[k] <= g):
                    raise ValueError('Invalid subset')
        groups[key][entry] = r
    if not groups:
        raise ValueError('Missing data')
    for (panel, arm, view), items in groups.items():
        ref = {k: (v['gt'], v.get('small')) for k, v in items.items()}
        if expected.setdefault(panel, ref) != ref:
            raise ValueError('Inconsistent truth across arms')
        count, n, rare, small = EXPECTED[panel]
        designs = {k for k, label in items}
        if len(designs) != count or set(items) != {(k, l) for k in designs for l in LABELS}:
            raise ValueError('Missing design or class')
        out = dict(panel=panel, arm=arm, view=view)
        vals = list(items.values())
        for field in (FIELDS[:3] if cls else FIELDS):
            out[field] = sum(r[field] for r in vals)
            if field in {'gt', 'hit', 'geo', 'pred'}:
                out['rare_'+field] = sum(r[field] for r in vals if r['label'] in RARE)
        if out['gt'] != n or out['rare_gt'] != rare or (not cls and out['small'] != small):
            raise ValueError('Incorrect panel size')
        if cls and any(sum(r['gt'] - r['pred'] for r in vals if r['design'] == d) for d in designs):
            raise ValueError('Each query needs one answer')
        out['sae'] = sum(abs(r['gt'] - r['pred']) for r in vals)
        out['f1'] = 2*out['hit']/(n + out['pred'])
        out['rare_fp'] = out['rare_pred'] - out['rare_hit']
        out['rare_f1'] = 2*out['rare_hit']/(rare + out['rare_pred'])
        yield out


def compute(root):
    cells = list(aggregate(records(root, 'cells')))
    given = list(aggregate(records(root, 'classes'), True))
    folds = list(aggregate(records(root, 'folds'), True))
    keys = {(r['panel'], r['arm'], r['view']) for r in cells}
    if keys != {(p, a, v) for p in ['new', 'previous', 'native', 'down']
                for a in ['P1', 'A', 'B', 'C'] for v in ['base', 'zoom', 'prior', 'supplement']
                if p in {'new','previous'} or a == 'P1' or v == 'base'}:
        raise ValueError('Missing detection variant')
    if {(r['panel'], r['arm']) for r in given} != {
            (p, m) for p in ['new', 'previous'] for m in
            ['seed','expanded','weighted','board','both','shuffled']}:
        raise ValueError('Missing classifier')
    if {r['arm'] for r in folds} != {'expanded','weighted','both','bank','permuted'}:
        raise ValueError('Missing grouped control')
    return cells, given + folds


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1] / 'docs/development/package'
    for name, actual in zip(['detection', 'recognition'], compute(root)):
        with (root / (name+'.csv')).open(encoding='utf-8-sig', newline='') as handle:
            expected = list(csv.DictReader(handle))
        if expected != [{k: str(v) for k,v in item.items()} for item in actual]:
            raise ValueError('Changed summary: ' + name)
        print(name, len(actual), 'aggregates verified')
