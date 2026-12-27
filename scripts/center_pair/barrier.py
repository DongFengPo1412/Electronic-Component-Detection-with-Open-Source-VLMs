"""Fail-closed pair and inference receipts."""
from core import *
MARKS=(0,34,67,101,134)
def train_check(seed):
    verify(E/'train.lock.json',True)
    run=D/'runs'
    src=[run/f'{seed}{a}'for a in 'AB']
    fit=read(D/'fit.json')
    import random
    rng=random.Random(seed);sched=[]
    for ep in [1,2]:
        q=list(fit);rng.shuffle(q)
        sched.extend([[x['uid'] for x in q[i:i+8]] for i in range(0,len(q),8)])
    steps=[];meta=[];snap=[];summary=[]
    for arm,path in zip('AB',src):
        verify(path/'trained.json',True)
        cfg=read(path/'init.json')
        assert cfg['weight']==(0.1 if arm=='B' else 0.0) and cfg['seed']==seed
        meta.append(cfg);ss=[json.loads(z)for z in raw(path/'updates.jsonl').splitlines()]
        assert [r['ids']for r in ss]==sched and [r['step']for r in ss]==list(range(1,135))
        assert cfg['train']==sha(D/'fit.json')
        assert all(math.isfinite(r[k]) and r[k]>0 for r in ss for k in ('gradnorm','merger','lr','peak_mib'))
        assert all(r['head']==0 if arm=='A' else r['head']>0 for r in ss)
        assert all(math.isfinite(l)for r in ss for qs in r['loss']for l in qs)
        steps.append(ss)
        snap.append([read(path/str(i)/'checkpoint.json')['signature']for i in MARKS])
        summary.append(dict(arm=arm,seed=seed,observed=len(ss),batch=8,unique=len({u for r in ss for u in r['ids']}),wall=read(path/'trained.json')['wall'],peak=max(r['peak_mib']for r in ss)))
    a,b=meta;sa,sb=steps
    assert all(a[k]==b[k]for k in ('train','order','model'))
    assert a['order']==hashb(compact(sched).encode())
    assert all(x['lr']==y['lr'] for x,y in zip(sa,sb))
    assert sa[0]['loss']==sb[0]['loss'] and sa[0]['grad']!=sb[0]['grad'] and sa[0]['after']!=sb[0]['after']
    assert [x==y for x,y in zip(*snap)]==[True,False,False,False,False]
    return summary,src
def prepare(seed):
    root=E/f's{seed}'
    trx,src=train_check(seed)
    files=[HERE/x for x in ('generate.py','barrier.py','core.py','dslr_tiling_r69.py','metrics.py','evaluate.py','crosscheck.py')]
    files+=[E/'train.lock.json',E/'train.lock.ok',W/'protocol.md',W/'model.json']
    for name,role in [('probe','train'),('valscreen','val'),('panels','dev')]:
        man=D/f'{name}_input.json'
        files.append(man)
        for r in read(man):
            assert set(r)=={'uid','side','tile','group','file_sha256'}
            f=D/role/(r['uid']+'.png');assert sha(f)==r['file_sha256']
    for p in src:
        files+=[p/'trained.json',p/'trained.ok']+[Path(k)for k in read(p/'trained.json')['files']]
    for f,h in read(W/'model.json')['weights'].items():assert sha(f)==h
    seal(root/'predict.lock.json',files,training=trx,same_zero=True,same_first_losses=True,diverged_at_update=True,utc_before_prediction=utc(),plan=sha(W/'protocol.md'))
def finish(seed):
    folder=E/f's{seed}';p=folder/'responses'
    verify(folder/'predict.lock.json',True)
    files=[p/'completed.json']
    calls=0
    for a in 'AB':
        for t in MARKS:
            if not t and a=='B':continue
            ck=sha(D/'runs'/f'{seed}{a}'/str(t)/'adapter_model.safetensors')
            for role in (('probe','val','dev') if t==134 else ('probe','val')):
                tag={'probe':'probe','val':'valscreen','dev':'panels'}[role]
                items=read(D/f'{tag}_input.json');boards=set(z['side']for z in items)
                for b in sorted(boards):
                    box=p/f'{a}{t}'/f'{role}_{b}.board'
                    rec=read(box);rr=box.with_suffix('.jsonl')
                    rows=[json.loads(s) for s in raw(rr).splitlines()]
                    assert sha(rr)==rec['hash'] and rec['checkpoint']==ck
                    assert rec['count']==len(rows)
                    assert [(r['uid'],r['source'])for r in rows]==[(r['uid'],r['file_sha256'])for r in sorted(items,key=lambda x:x['tile']['tile_index']) if r['side']==b]
                    assert all(x['checkpoint']==ck for x in rows)
                    calls+=len(rows);files.extend([box,rr])
    assert calls==9*(59+16)+2*506==1687
    assert set(files)=={q for q in p.rglob('*') if q.is_file()}
    seal(folder/'outputs.lock.json',files,calls=calls,inputs=sha(folder/'predict.lock.json'),steps=MARKS,development_scored=False)
if __name__=='__main__':
    {'prepare':prepare,'finish':finish}[sys.argv[1]](int(sys.argv[2]))
