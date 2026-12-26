"""Recompute the spatial experiment totals from public per-image counts and ranks."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

ARMS = ['P1','RT','A426','B426','C426','A427','B427','C427']
LABELS = ['capacitor','resistor','inductor','diode','transistor','ic']
RARE = set(LABELS[2:5])


def pooled(rows, n):
    """All-point precision envelope. Group equal scores, no interpolation to full recall."""
    if n == 0:
        return None
    by = defaultdict(Counter)
    for score, hit in rows:
        assert 0 <= score <= 1 and hit in (0, 1)
        by[score][hit] += 1
    tp = seen = 0
    steps = []
    for s in sorted(by, reverse=True):
        tp += by[s][1]
        seen += sum(by[s].values())
        steps.append((by[s][1], tp/seen))
    assert tp <= n
    maximum = area = 0.
    for delta, precision in reversed(steps):
        maximum = max(maximum, precision)
        area += delta * maximum
    return area / n


def summarize(cells, ranks):
    events = defaultdict(list)
    for row in ranks:
        key = tuple(row[k] for k in ('panel','arm','view'))
        events[key].append((float(row['score']), int(row['hit'])))
    result = []
    for panel, view, images in [('fresh','zoom',5), ('fresh','base',5), ('dslr','base',6)]:
        for arm in ARMS:
            lines = [r for r in cells if (r['panel'],r['view'],r['arm']) == (panel,view,arm)]
            assert len(lines) == len(set((x['image'],x['label']) for x in lines)) == images*6
            assert set(r['label'] for r in lines) == set(LABELS)
            def total(field, included=LABELS):
                return sum(int(x[field]) for x in lines if x['label'] in included)
            gt, pred, hit = [total(k) for k in ('gt','pred','hit')]
            assert gt > 0 and hit <= min(gt,pred)
            row = dict(panel=panel,view=view,arm=arm,gt=gt,pred=pred,hit=hit,
                       fp=pred-hit,fn=gt-hit,f1=round(200*hit/(gt+pred),4),
                       sae=sum(abs(int(x['gt'])-int(x['pred'])) for x in lines))
            for k in ['geo','small','small_geo','small_hit','hit40','r_to_rare','rare_to_r']:
                row[k] = total(k)
            for group, subset in [('rare',RARE),('r',{'resistor'})]:
                for k in ('gt','hit','geo','pred'):
                    row[group+'_'+k] = total(k, subset)
            p = events[panel,arm,view]
            assert sum(s>=.25 for s,y in p) == pred
            assert sum(y for s,y in p if s>=.25) == hit
            row['micro_ap50_floor05'] = round(pooled(p,gt)*100,5)
            result.append(row)
    return result


def audit(root):
    def rows(name):
        with (root / (name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    actual = summarize(rows('cells'),rows('ranks'))
    assert [{k:str(v) for k,v in row.items()} for row in actual] == rows('summary')
    assert len(rows('curves')) == 72
    for a in actual:
        if a['panel']=='fresh' and a['view']=='zoom':
            print(a['arm'],a['hit'],a['fp'],a['small_hit'],a['rare_hit'],a['sae'])
    print('Verified',len(actual),'summaries')


if __name__ == '__main__':
    audit(Path(__file__).resolve().parents[1]/'docs'/'development'/'spatial')
