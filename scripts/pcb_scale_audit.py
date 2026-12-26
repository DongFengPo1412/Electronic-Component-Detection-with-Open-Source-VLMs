"""Offline cross-check of published PCB scale counts. No model or image access."""
import csv
from collections import defaultdict
from pathlib import Path


def audit(root):
    def rows(name):
        with (root / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def index(data, fields):
        result = {tuple(r[k] for k in fields): r for r in data}
        require(len(result) == len(data), "Duplicate key")
        return result

    def report(items):
        groups = defaultdict(list)
        for r in items:
            groups[r['id']].append(r)
        count = 0
        for lines in groups.values():
            outputs = {int(r['total_pred']) for r in lines}
            require(len(outputs) == 1, "Inconsistent output counts")
            count += outputs.pop()
        return tuple(sum(int(r[k]) for r in items) for k in ('gt', 'hit', 'geo')) + (count,)

    dev, photo = rows("development"), rows("photo")
    for data, key in [(dev, "mode"), (photo, "source")]:
        ix = index(data, [key, 'id', 'label', 'arm'])
        for (s, i, label, arm), r in ix.items():
            g, t, z, p = (int(r[x]) for x in ('gt', 'hit', 'geo', 'pred'))
            require(0 <= t <= min(g, p) and 0 <= z <= g, "Invalid match")
            auto = ix[s, i, label, 'auto']
            require(auto['gt'] == r['gt'] and r['choice'] == auto['choice'], "Pairing")
            for method in ('base', 'zoom'):
                picked = ix[s, i, label, method]
                if method == auto['choice']:
                    require(dict(auto, arm=method) == picked, "Routing mismatch")
            require(auto['choice'] in ('base', 'zoom'), "Invalid choice")
    summary = rows("groups")
    for r in summary:
        if r['group'] != 'ALL' or r['part'] != 'all':
            continue
        sub = [v for v in dev if v['mode'] == r['mode'] and v['arm'] == r['arm']]
        g, t, z, m = report(sub)
        require(len(sub) == 36 and g == 583 and m == sum(int(v['pred']) for v in sub), "Dev cells")
        require((g, t, z, m) == tuple(int(r[k]) for k in ('gt', 'hit', 'geo', 'pred')), "Dev totals")
        require(sum(abs(int(v['gt'])-int(v['pred'])) for v in sub) == int(r['sae']), "Dev counts")
        require(abs(float(r['f1']) - 200*t/(g+m)) < .000051, "Dev F1")
    sizes = {'oyu': 5, 'mid': 35, 'full': 432, 'wang': 63}
    checked = 0
    for r in rows("coverage"):
        if r['day'] != 'all' or r['label'] != 'all':
            continue
        name = r['set']
        src = 'kg' if name in ('mid', 'full') else name
        chosen = [v for v in photo if v['source'] == src and v['arm'] == r['arm']
                  and (name != 'mid' or v['primary'] == '1')]
        require(len({v['id'] for v in chosen}) == sizes[name], "Photo count")
        require(report(chosen) == tuple(int(r[k]) for k in ('gt', 'hit', 'geo', 'out_all_classes')),
                "Photo summary mismatch")
        checked += 1
    require(checked == 13, "Incomplete external summary")
    pairs = rows("paired")
    require(len(pairs) == len(index(pairs, ['target'])) == 44, "Rare target set")
    for r in rows("readouts"):
        if r['arm'] in ('base', 'expanded') and r['split'] == 'fixed':
            require(int(r['rare_tp']) == sum(int(v[r['arm']+'_hit']) for v in pairs), "Rare hits")
    bridge = rows("bridge_detail")
    for r in rows("bridge"):
        sub = [v for v in bridge if r['mode'] == v['mode'] and r['arm'] == v['arm']]
        g, t, _, m = report(sub)
        require(len(sub) == 36 and g == 583 and t == int(r['hit']) and m == int(r['pred']), "Bridge")
        require(sum(abs(int(v['gt'])-int(v['pred'])) for v in sub) == int(r['sae']), "Bridge counts")
    return checked


if __name__ == '__main__':
    default = Path(__file__).resolve().parents[1] / "docs/development/scale"
    print("Verified external summaries:", audit(default))
