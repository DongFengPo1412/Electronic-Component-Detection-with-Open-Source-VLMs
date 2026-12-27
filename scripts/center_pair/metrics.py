"""Continuous box scoring, exact decision comparisons, no weight or data dependencies."""
from core import *
from fractions import Fraction as F
def iou(a,b):
    l,t=map(max,a[:2],b[:2]);r,d=map(min,a[2:],b[2:])
    def area(u):return (u[2]-u[0])*(u[3]-u[1])
    v=max(0,r-l)*max(0,d-t)
    return v/(area(a)+area(b)-v)
def assignment(gt,pred):
    matrix=[[iou(p['bbox'],g['bbox']) for g in gt] for p in pred]
    def match(level):
        spare=set(range(len(gt)));hits=[]
        for i,p in enumerate(pred):
            best=max(((matrix[i][j],-j) for j in spare if gt[j]['label']==p['label']),default=(0,0))
            if best[0]>=level:
                hits.append([i,-best[1]]);spare.remove(-best[1])
        return hits
    # Augment paths from GT to predictions, independently of the ranked class-aware algorithm.
    match_p={}
    adj=[[k for k,r in enumerate(matrix) if r[j]>=.5] for j in range(len(gt))]
    def place(j,seen):
        for p in adj[j]:
            if p in seen:continue
            seen.add(p)
            if p not in match_p or place(match_p[p],seen):
                match_p[p]=j;return True
        return False
    for g in range(len(gt)):place(g,set())
    return dict(pairs50=match(.5),pairs75=match(.75),capacity=len(match_p))
def per_board(gt,pred,fams):
    assert set(gt)==set(pred)==set(fams)
    scores={};rows=[]
    for b in gt:
        g=gt[b];p=pred[b];out=assignment(g,p)
        scores[b]=out
        for k in K:
            a=sum(c['label']==k for c in g);z=sum(c['label']==k for c in p)
            count=lambda key:sum(g[j]['label']==k for _,j in out[key])
            tp=count('pairs50');r75=count('pairs75')
            rows.append(dict(board=b,group=fams[b],label=k,gt=a,pred=z,tp=tp,fp=z-tp,fn=a-tp,tp75=r75))
    return scores,rows
def ratio(n,d):return F(n,d) if d else F(0)
def fscore(rows):
    return ratio(2*sum(r['tp'] for r in rows),sum(r['gt']+r['pred']for r in rows))
def macro(rows):return sum(fscore([r for r in rows if r['label']==k])for k in K)/6
def summary(rows,capacity):
    assert len(rows)>0
    n={k:sum(r[k] for r in rows) for k in ['gt','pred','tp','fp','fn','tp75']}
    p,g,t=n['pred'],n['gt'],n['tp']
    sae=sum(abs(r['gt']-r['pred']) for r in rows)
    return dict(**n,precision=float(ratio(t,p)),recall=float(ratio(t,g)),f1=float(fscore(rows)),macro=float(macro(rows)),f175=float(ratio(n['tp75']*2,p+g)),sae=sae,mae=sae/len(rows),cells_positive=sum(r['gt']>0 for r in rows),exact_positive=sum(r['gt']>0 and r['gt']==r['pred'] for r in rows),perfect_positive=sum(r['gt']>0 and r['gt']==r['pred']==r['tp'] for r in rows),rare_tp=sum(r['tp']for r in rows if r['label']in RARE),rare_fp=sum(r['fp']for r in rows if r['label']in RARE),capacity=capacity)
def slice_rows(rows,g,omit=False):
    return [r for r in rows if (r['group']==g)!=omit]
def diff(a,b):
    delta=fscore(b)-fscore(a)
    return dict(a=float(fscore(a)),b=float(fscore(b)),difference_pp=float(delta*100),sign=int(delta>0)-int(delta<0))
def verdict(a,b,ca,cb):
    assert {(r['board'],r['group'],r['label'],r['gt'])for r in a}=={(r['board'],r['group'],r['label'],r['gt'])for r in b}
    groups=sorted({r['group'] for r in a})
    assert len(groups)==4 and len(a)==len(b)==36
    group={g:diff(slice_rows(a,g),slice_rows(b,g)) for g in groups}
    omit={g:diff(slice_rows(a,g,True),slice_rows(b,g,True))for g in groups}
    hits=lambda rows,k:sum(r['tp']for r in rows if r['label']==k)
    lost=[k for k in K if hits(a,k)>0 and hits(b,k)==0]
    ma,mb=summary(a,ca),summary(b,cb)
    gates=dict(micro=fscore(b)-fscore(a)>=F(1,100),macro=macro(b)-macro(a)>=F(-1,100),
               majority=sum(z['sign']>0 for z in group.values())>=3,
               omissions=min(z['sign']for z in omit.values())>=0,
               classes=not lost,fp=mb['fp']<=ma['fp'],locations=cb>ca)
    protect=dict(count=mb['sae']<=ma['sae'],positive=mb['exact_positive']>=ma['exact_positive'],
                 rare=mb['rare_tp']>=ma['rare_tp'] and mb['rare_fp']<=ma['rare_fp'])
    return dict(A=ma,B=mb,overall=diff(a,b),macro_difference_pp=float((macro(b)-macro(a))*100),
        groups=group,omit=omit,lost_classes=lost,gates=gates,advance=all(gates.values()),other_protections=protect)
def training_flags(tr,val):
    assert len(tr)==len(val)==5
    positions=[i for i in range(1,5)if max(val[:i])-val[i]>=F(1,50)]
    over=[i for i in range(2,5)if i in positions and i-1 in positions and tr[i-2]<tr[i-1]<tr[i]]
    return dict(consecutive_overfit_mark_indices=over,endpoint_drop=4 in positions,peak_to_endpoint_pp=float((max(val)-val[-1])*100))
