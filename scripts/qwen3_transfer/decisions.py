"""Deterministic G, K and detector-control decisions on already generated signals."""
from __future__ import annotations
import math, hashlib
from PIL import Image, ImageOps
from dslr_tiling_r69 import CANONICAL_SIX,generate_padded_tiles_768, render_tile_image, reconstruct_board_from_tile_preds, same_class_nms
import recipes as cfg
LABELS=list(CANONICAL_SIX)
ROT=('orig','rot90','rot180','rot270')
def rgb(im):
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def proposal_grid(size, items):
    specs,stride=generate_padded_tiles_768((0,0,*size))
    assert stride==614 and set(items)==set(range(len(specs)))
    return reconstruct_board_from_tile_preds(specs,items,iou_thresh=.50)
def crop(im,bb,branch,rot):
    if branch=='v6':
        return cfg.render_redbox_crop_v5(im,bb,out_size=448,context_scale=1.8,min_side=96.0,aug=rot,box_expand=0,box_width=3)
    if branch=='v8':
        return cfg.render_redbox_crop_v5(im,bb,out_size=504,context_scale=2.6,min_side=128.,aug=rot,box_expand=.05,box_width=2)
    if branch=='E':
        assert rot=='orig'
        return cfg.render_wide_redbox_crop(im,(0,0,*im.size),bb,ctx=2.6,out_side=504)
    raise ValueError(branch)
def finish_k(proposals,branch6,branch8):
    rows=[]
    for i,b in enumerate(proposals):
        def avg(probs):
            rr=probs[b['id']]
            assert len(rr)==4 and set(rr)==set(ROT)
            for v in rr.values(): assert set(v)==set(cfg.VALID_7) and all(0<=x<=1 and math.isfinite(x) for x in v.values()) and abs(sum(v.values())-1)<1e-4
            return {k:round(sum(rr[s][k] for s in ROT)/4,6) for k in cfg.VALID_7}
        u,v=avg(branch6),avg(branch8)
        probs={k:(u[k]*.5+v[k]*.5) for k in cfg.VALID_7}
        winner=max(cfg.VALID_7,key=probs.get)
        fg=max(LABELS,key=probs.get)
        rows.append(dict(id=b['id'],index=i,bbox=b['bbox'],orig_label=b['label'],winner=winner,fg=fg,score=round(probs[winner],6),probs=probs))
    arms={'G':proposals}
    for reject,relabel in ((0,0),(0,1),(1,0),(1,1)):
        key=f'K{reject}{relabel}'
        accepted=cfg.nms([dict(p,label=(p['fg'] if relabel else p['orig_label'])) for p in rows if not reject or p['winner']!='background'])
        arms[key]=[{k:b[k] for k in ('id','bbox','label','score')} for b in accepted]
    for p in rows:
        p['status']={key:('background' if key.startswith('K1') and p['winner']=='background' else ('retained' if any(q['id']==p['id'] for q in boxes) else 'nms')) for key,boxes in arms.items() if key!='G'}
    return arms,rows
def controls(proposals,answers):
    d=same_class_nms([p for p in proposals if p['score']>=.25],iou_thresh=.5)
    e=[];tr=[]
    for p in proposals:
        v=answers[p['id']]
        change=v in LABELS and p['score']<.75
        label=v if change else p['label']
        if v!='background':e.append(dict(p,label=label))
        tr.append(dict(id=p['id'],original=p['label'],review=v,updated=label if v!='background' else None))
    e=same_class_nms(e,iou_thresh=.5)
    for r in tr:r['kept']=r['id'] in {b['id'] for b in e}
    return {'C':proposals,'D':d,'E':e},tr
