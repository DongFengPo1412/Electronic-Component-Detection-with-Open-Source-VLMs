"""Frozen localized PCB comparison. No model or network required."""
from __future__ import annotations
from collections import Counter
from fractions import Fraction
from statistics import median
from math import isfinite

LABELS='capacitor resistor inductor diode transistor ic'.split()
RARE={'diode','inductor','transistor'}
REVIEW=['G','K00','K10','K01','K11']
CTRL=['C','D','E']
def unique(rows):
    for z in rows:
        assert z['label'] in LABELS
        a,b,c,d=z['bbox']
        assert all(map(isfinite,(a,b,c,d))) and 0<=a<c and 0<=b<d
    assert len(rows)==len({x['id'] for x in rows})
def iou(b,g):
    a=max(0,min(b[2],g[2])-max(b[0],g[0]))*max(0,min(b[3],g[3])-max(b[1],g[1]))
    if a==0:return 0.
    return a/((b[2]-b[0])*(b[3]-b[1])+(g[2]-g[0])*(g[3]-g[1])-a)
def matches(p,g,th=.5,typed=True):
    """Prediction order is fixed upstream. Tie goes to earlier unused truth."""
    unique(p);unique(g)
    free={a['id']:a for a in g}
    out=[]
    for b in p:
        pool=[(iou(b['bbox'],z['bbox']),z['id']) for z in free.values() if not typed or z['label']==b['label']]
        if not pool:continue
        v,j=max(pool,key=lambda t:t[0])
        if v>=th:
            out.append((b['id'],j));del free[j]
    return out
def ratio(x,d):
    return Fraction(x,d) if d>0 else None
def percent(x):
    return round(float(x)*100,5) if x is not None else None
def total(r,field):
    return sum(int(k[field]) for k in r)
def view(r,allow_full=False):
    n=total(r,'gt');p=total(r,'pred');tp=total(r,'tp');t75=total(r,'tp75')
    rare=[a for a in r if a['label'] in RARE]
    m={'gt':n,'pred':p,'tp':tp,'tp75':t75,'recall_pct':percent(ratio(tp,n)),'recall75_pct':percent(ratio(t75,n)),
       'geo':total(r,'geo'),'covered':total(r,'covered'),'rare_gt':total(rare,'gt'),'rare_tp':total(rare,'tp')}
    full={'fp':None,'fn':None,'micro_f1_pct':None,'precision_pct':None,'f1_75_pct':None,'macro6_pct':None,'sae':None,'mae':None,'positive_cells':None,'positive_exact':None,'box_exact':None,'absent_fp_cells':None}
    if allow_full:
        pos=[k for k in r if int(k['gt'])>0]
        sae=sum(abs(int(k['gt'])-int(k['pred'])) for k in r)
        cls=byclass(r)
        macro=sum([f1(v) for v in cls.values()],Fraction())/6 if all(total(v,'gt') for v in cls.values()) else None
        full.update(fp=p-tp,fn=n-tp,micro_f1_pct=percent(ratio(2*tp,n+p)),precision_pct=percent(ratio(tp,p)),
                   f1_75_pct=percent(ratio(2*t75,n+p)),macro6_pct=percent(macro),sae=sae,mae=round(sae/len(r),6),
                   positive_cells=len(pos),positive_exact=sum(int(v['pred'])==int(v['gt']) for v in pos),
                   box_exact=sum(int(v['pred'])==int(v['gt'])==int(v['tp']) for v in pos),
                   absent_fp_cells=sum(int(v['gt'])==0 and int(v['pred'])>0 for v in r))
    return {**m,**full}
def f1(r):
    return ratio(2*total(r,'tp'),total(r,'pred')+total(r,'gt'))
def byclass(r):
    return {l:[x for x in r if x['label']==l] for l in LABELS}
def reduce_records(cells,unit):
    keys=list(dict.fromkeys(tuple(r[t] for t in unit) for r in cells))
    return [{**dict(zip(unit,key)),**view([k for k in cells if tuple(k[t] for t in unit)==key],key[0]!='external')} for key in keys]
def aggregates(cells):
    return {tag:reduce_records(cells,cols) for tag,cols in [
       ('totals',['panel','arm']),('by_photo',['panel','arm','photo']),('by_family',['panel','arm','family']),('by_label',['panel','arm','label'])]}
def changed(hits):
    out=[]
    for panel in dict.fromkeys(k['panel'] for k in hits):
        rows=[k for k in hits if k['panel']==panel]
        for before,after in [('G','K11'),('K00','K10'),('K00','K01'),('K01','K11'),('C','E'),('D','E')]:
            if rows[0][before] in ('',None):continue
            for unit in ('all','family','photo','label'):
                for name in (['all'] if unit=='all' else dict.fromkeys(q[unit] for q in rows)):
                    s=[q for q in rows if unit=='all' or q[unit]==name]
                    out.append(dict(panel=panel,before=before,after=after,unit=unit,name=name,gt=len(s),
                           retained=sum(int(q[before]) and int(q[after]) for q in s),
                           gained=sum(not int(q[before]) and int(q[after]) for q in s),
                           lost=sum(int(q[before]) and not int(q[after]) for q in s),
                           neither=sum(not int(q[before]) and not int(q[after]) for q in s)))
    return out
def paired_sensitivity(cells):
    ans=[]
    for panel in dict.fromkeys(x['panel'] for x in cells):
        q=[r for r in cells if r['panel']==panel]
        for a,b in [('G','K11'),('C','E'),('D','E')]:
            r0=[x for x in q if x['arm']==a];r1=[x for x in q if x['arm']==b]
            if not r0:continue
            for omit in ['none']+sorted(set(x['family'] for x in q)):
                r,t=([x for x in rows if x['family']!=omit] for rows in (r0,r1))
                g=total(r,'gt'); assert g==total(t,'gt') and g>0
                diff=total(t,'tp')-total(r,'tp')
                ans.append(dict(panel=panel,reference=a,review=b,omit=omit,gt=g,net_hit=diff,recall_pp=percent(ratio(diff,g)),
                       micro_f1_pp=None if panel=='external' else percent(f1(t)-f1(r)),
                       delta_sae=None if panel=='external' else view(t,True)['sae']-view(r,True)['sae']))
    return ans
def evaluate_image(stamp,g,arms):
    cells=[];ledger=[];ids={}
    for name,p in arms.items():
        m=matches(p,g);m75=matches(p,g,.75);mg=matches(p,g,typed=False)
        ids[name]=(set(j for i,j in m),set(j for i,j in m75),set(j for i,j in mg))
        covered={z['id'] for z in g if any(iou(z['bbox'],r['bbox'])>=.5 for r in p)}
        for threshold,ms in [('50',m),('75',m75),('geo',mg)]:
            ledger.extend(dict(photo=stamp['photo'],arm=name,test=threshold,pid=i,gid=j) for i,j in ms)
        for lab in LABELS:
            gt={k['id'] for k in g if k['label']==lab}
            cols=[len(v & gt) for v in ids[name]]
            cells.append(dict(**stamp,arm=name,label=lab,gt=len(gt),pred=sum(b['label']==lab for b in p),
                              tp=cols[0],tp75=cols[1],geo=cols[2],covered=len(gt&covered)))
    hits=[dict(**stamp,object=i,label=t['label'],**{tag:int(t['id'] in ids[tag][0]) if tag in ids else None for tag in REVIEW+CTRL}) for i,t in enumerate(g)]
    return cells,hits,ledger
