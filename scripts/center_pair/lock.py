from core import *
def guard(seed):
    if seed!=17:assert read(E/'s17'/'decision.json')['advance'] is True
    verify(E/'train.lock.json',True)
def freeze():
    from prepare import labels
    cf=read(W/'private.json')
    tr=read(D/'fit.json');va=read(D/'validation.json');dev=read(D/'dev.json')
    fit=[x['uid']for x in tr]
    assert len(tr)==len(set(fit))==536 and sum(len(x['refs']) for x in tr)==2310
    assert all(set(r['refs']) and len(set(r['refs']))==len(r['refs']) or not r['refs'] for r in tr)
    assert len(va)==64 and len(dev)==506
    v=[r for r in read(D/'validation_input.json') if not next(x for x in va if x['uid']==r['uid'])['flat']]
    assert len(v)==59 and len(set(x['rgb']for x in va if x['flat']))==1
    vv=[r for r in va if not r['flat']]
    assert len({r['rgb'] for r in tr+vv+dev})==sum(len({r['rgb']for r in pool})for pool in (tr,vv,dev))
    gt=read(D/'nondev.json');seen=Counter()
    for r in vv:
        m=r['tile']
        for a in gt[r['side']]:
            l,u,h,d=a['bbox']
            if m['own_gx1']<=(l+h)/2<m['own_gx2'] and m['own_gy1']<=(u+d)/2<m['own_gy2']:seen[a['label']]+=1
    assert seen==read(W/'corrections.json')['val_counts']
    assert len({r['rgb']for r in tr})==536
    assert read(W/'final_overlap.json')['summary']['cross_exact']==read(W/'final_overlap.json')['summary']['near']==[]
    assert all(max(x['forward'][1:]+x['flipped'][1:]+x['reverse'][1:])<.01 for x in read(W/'alignment.json')[:-1])
    assert not any(r['flat'] for r in tr)
    assert read(W/'feasibility.json')['trials'][0]['after']==read(W/'feasibility.json')['trials'][1]['after']
    assert {r['uid']for r in read(D/'probe.json')}<=set(fit)
    for name,ls in [('valscreen',v),('panels',[{k:r[k]for k in ('uid','side','group','tile','file_sha256')}for r in dev])]:
        p=D/(name+'_input.json')
        if p.exists():assert read(p)==ls
        else:put(p,ls)
    files=[W/s for s in ('private.json','audit.json','corrections.json','alignment.json','final_overlap.json','model.json','feasibility.json','protocol.md')]
    files+=[HERE/k for k in ('core.py','train_pair.py','dslr_tiling_r69.py','prepare.py','rebalance.py','lock.py','isofinal.py')]
    files+=[D/(k+'.json')for k in ('fit','probe','probe_input','validation','dev','nondev','valscreen_input','panels_input')]
    for name,ls in [('train',tr),('val',vv),('dev',dev)]:
        for r in ls:
            assert ROLE[r['side'].split('_')[0]]==name
            f=D/name/(r['uid']+'.png');assert sha(f)==r['file_sha256']
    seal(E/'train.lock.json',files,model=cf['weights'],plan=cf['plan'],dev_reserved=True)
if __name__=='__main__':freeze()
