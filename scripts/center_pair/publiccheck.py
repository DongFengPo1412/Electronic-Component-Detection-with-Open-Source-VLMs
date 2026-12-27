"""Recompute center-pair gate results from public aggregate files without loading a model."""
from pathlib import Path
import sys
from metrics import *

def integer_table(f,fields):
    ans=table(f)
    for r in ans:
        for k in fields:r[k]=int(r[k])
    return ans

def same(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b),(list(a),list(b))
        for k in a:same(a[k],b[k])
    elif isinstance(a,float):assert abs(a-float(b))<1e-10,(a,b)
    else:assert a==b,(a,b)

def compute(directory):
    rows=integer_table(directory/'cells.csv','step gt pred tp fp fn tp75'.split())
    assert all(min(x[k]for k in ['gt','pred','tp','fp','fn','tp75'])>=0 and x['tp']+x['fp']==x['pred'] and x['tp']+x['fn']==x['gt'] and x['tp75']<=min(x['pred'],x['gt']) for x in rows)
    outputs=table(directory/'totals.csv')
    keys=lambda x:(x['arm'],int(x['step']),x['role'])
    marks=[0,34,67,101,134]
    expected=set(itertools.product('AB',marks,('probe','val')))|{(a,134,'dev')for a in 'AB'}
    assert len(outputs)==len(expected) and {keys(r)for r in outputs}=={keys(r)for r in rows}==expected
    micros={};ends={};caps={}
    for r in outputs:
        arm,step,role=id0=keys(r)
        cls=[w for w in rows if keys(w)==id0]
        assert len({(x['board'],x['label'])for x in cls})==len(cls)
        assert all(x['label']in K and x['group']==GROUP[x['board'].split('_')[0]]for x in cls)
        assert len(cls)==6*len({x['board']for x in cls})
        k=int(r['capacity'])
        calc=summary(cls,k)
        for name,v in calc.items():same(v,float(r[name]))
        assert calc['tp']<=k<=min(calc['gt'],calc['pred'])
        assert int(r['calls'])=={'dev':506,'probe':16,'val':59}[role]
        assert int(r['gt'])=={'dev':583,'probe':60,'val':91}[role]
        micros[id0]=fscore(cls)
        if role=='dev':
            ends[arm]=cls;caps[arm]=k
            assert len(cls)==36
    assert sum(int(r['calls']) for r in outputs if int(r['shared_zero'])==0)==1687
    m=integer_table(directory/'boards.csv','capacity'.split())
    for arm in 'AB':
        brd=[b for b in m if b['arm']==arm]
        assert len(brd)==len(set(b['board']for b in brd))==6
        assert sum(b['capacity']for b in brd)==caps[arm]
        for b in brd:
            sub=[x for x in ends[arm] if x['board']==b['board']]
            for name,v in summary(sub,b['capacity']).items():same(v,float(b[name]))
    result=verdict(ends['A'],ends['B'],caps['A'],caps['B'])
    result['monitor']={a:training_flags(*[[micros[a,i,s] for i in marks] for s in ('probe','val')])for a in 'AB'}
    changes=integer_table(directory/'changes.csv','retained gained lost missed'.split())
    fields=('retained','gained','lost','missed')
    trans={k:sum(x[k]for x in changes) for k in fields}
    assert sum(trans.values())==583
    for r in ends['A']:
        a=[c for c in changes if (c['board'],c['label'])==(r['board'],r['label'])]
        rb=next(x for x in ends['B']if (x['board'],x['label'])==(r['board'],r['label']))
        assert sum(c[k]for k in fields for c in a)==r['gt']
        assert sum(c['retained']+c['lost']for c in a)==r['tp']
        assert sum(c['retained']+c['gained']for c in a)==rb['tp']
    result['transitions']={k:v for k,v in trans.items()if v}
    result['seed']=int(directory.name[1:])
    same(result,read(directory/'decision.json'))
    return result

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    d=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'docs/development/center_pair'
    scripts=read(d/'versions.json')['script_sha256_normalized_lf']
    for filename,expected in scripts.items():
        assert Path(filename).name==filename and hashb((HERE/filename).read_bytes().replace(b'\r\n',b'\n'))==expected,filename
    for rec in read(d/'manifest.json')['files']:
        f=d/rec['path']
        assert f.resolve().is_relative_to(d.resolve()) and hashb(f.read_bytes().replace(b'\r\n',b'\n'))==rec['sha256'],rec['path']
    seeds=[17]
    for seed in seeds:
        obj=compute(d/f's{seed}')
        print('seed',seed,'A: %.4f%% B: %.4f%%'%tuple(obj[u]['f1']*100 for u in 'AB'),obj['gates'])
        if seed==17 and obj['advance']:seeds.extend((43,89))
    assert {int(k.name[1:]) for k in d.glob('s[0-9]*')if k.is_dir()}==set(seeds)
    print('Aggregate checks passed. Raw matching, isolation and timing require the local evidence.')
