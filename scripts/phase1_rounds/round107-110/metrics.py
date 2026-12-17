"""Deterministic class-aware PCB box scoring and maximum geometric coverage."""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

LABELS=("capacitor","resistor","inductor","diode","transistor","ic")

def box(item):
    for key in ("bbox","bbox_xyxy"):
        if key in item:
            return item[key]
    raise ValueError("Missing xyxy box")

def iou(first, second):
    x=max(0,min(first[2],second[2])-max(first[0],second[0]))
    y=max(0,min(first[3],second[3])-max(first[1],second[1]))
    area=x*y
    return area/((first[2]-first[0])*(first[3]-first[1])+(second[2]-second[0])*(second[3]-second[1])-area) if area else 0.0

def match(preds, targets, threshold=.5):
    assigned={}
    for pi in sorted(range(len(preds)),key=lambda i:(-preds[i].get("score",1),i)):
        p=preds[pi]
        ranked=[(iou(box(p),box(g)),gi) for gi,g in enumerate(targets) if gi not in assigned and p["label"]==g["label"]]
        if ranked:
            ov,gi=max(ranked,key=lambda pair:(pair[0],-pair[1]))
            if ov>=threshold:
                assigned[gi]=pi
    return assigned

def matrix(preds, targets):
    if not (preds and targets):
        return np.zeros((len(preds),len(targets)))
    a=np.array([box(x) for x in preds],float)[:,None,:]
    b=np.array([box(x) for x in targets],float)[None,:,:]
    cross=np.maximum(0,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(2)
    union=(a[:,:,2:]-a[:,:,:2]).prod(2)+(b[:,:,2:]-b[:,:,:2]).prod(2)-cross
    return np.divide(cross,union,out=np.zeros_like(cross),where=union>0)

def match_independent(preds, targets, threshold=.5):
    ov=matrix(preds,targets)
    assigned={}
    order=np.argsort([-f.get("score",1) for f in preds],kind="stable")
    for pi in order:
        ok=[gi for gi,t in enumerate(targets) if t["label"]==preds[pi]["label"] and gi not in assigned and ov[pi,gi]>=threshold]
        if ok:
            gi=max(ok,key=lambda i:ov[pi,i])
            assigned[gi]=int(pi)
    return assigned

def geometry(ov):
    adjacency=[sorted(np.flatnonzero(ov[:,gi]>=.5),key=lambda pi:(-ov[pi,gi],pi)) for gi in range(ov.shape[1])]
    matched={}
    def augment(gi,visited):
        for pi in adjacency[gi]:
            if pi in visited:continue
            visited.add(pi)
            if pi not in matched or augment(matched[pi],visited):
                matched[pi]=gi
                return True
        return False
    for gi in range(ov.shape[1]):
        augment(gi,set())
    exact=maximum_bipartite_matching(csr_matrix(ov>=.5),perm_type="column") if ov.size else []
    assert len(matched)==sum(x>=0 for x in exact)
    used=set()
    greedy=set()
    for pi,gi in sorted(zip(*np.where(ov>=.5)),key=lambda pair:(-ov[pair],pair[1],pair[0])):
        if pi not in used and gi not in greedy:
            used.add(pi)
            greedy.add(gi)
    return {gi:int(pi) for pi,gi in matched.items()},len(greedy)

def prf(tp,fp,fn):
    return { "tp":tp,"fp":fp,"fn":fn,"gt":tp+fn,"pred":tp+fp,
             "precision":tp/(tp+fp) if tp+fp else None,
             "recall":tp/(tp+fn) if tp+fn else None,
             "f1":2*tp/(2*tp+fp+fn) if tp+fp+fn else None }

def unpack(preds,targets,ignores=()):
    a=match(preds,targets)
    b=match_independent(preds,targets)
    assert a==b,(a,b)
    a75=match(preds,targets,.75)
    assert a75==match_independent(preds,targets,.75)
    ignored={i for i,p in enumerate(preds) if i not in a.values() and any(iou(box(p),reg)>=.5 for reg in ignores)}
    ov=matrix(preds,targets)
    exact,greedy=geometry(ov)
    return a,a75,exact,greedy,ignored,ov

def self_test():
    cap=lambda b:dict(label="capacitor",bbox=b)
    t=[cap([0,0,10,10]),cap([0,0,10,10])]
    p=[cap([0,0,5,10]),cap([0,0,10,10]),dict(label="resistor",bbox=[0,0,10,10])]
    assert match(p,t)==match_independent(p,t)=={0:0,1:1}
    assert match(p,t,.75)==match_independent(p,t,.75)=={0:1}
    assert unpack([],t)[0]==unpack(p,[])[0]=={}
    assert prf(0,0,1)["f1"]==0 and prf(0,0,0)["f1"] is None
    assert len(geometry(np.array([[.8,.9],[.6,0]]))[0])==2
    assert unpack(p,t,[[0,0,10,10]])[4]=={2}
    assert iou([10,0,0,10],[0,0,10,10])==0

if __name__=="__main__":
    self_test()
    print("Synthetic scoring checks passed.")
