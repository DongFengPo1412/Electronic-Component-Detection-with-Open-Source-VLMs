"""Versioned fixes common to both arms. No iteration over model performance."""
from core import *
from prepare import teach
from dslr_tiling_r69 import generate_padded_tiles_768
from dataclasses import asdict
from types import SimpleNamespace
from tokenizers import Tokenizer
from PIL import Image
import numpy as np
def finish():
    src=read(W/'private.json')
    tok=Tokenizer.from_file(str(Path(src['base'])/'tokenizer.json'))
    tr=read(D/'train.json')
    full=read(D/'nondev.json')
    old={r['id'] for r in read(src['train600'])['rows']}
    def make(pic,t,name,sid,scale):
        obj=teach(t,full[sid])
        if scale!=1:
            for bb in obj['boxes']:
                i=bb['bbox_2d']
                bb['bbox_2d']=[round(min(1000,round(c*768/1000)*1000/t.valid_w)) for c in i]
            obj.update(centers=[[u*scale,v*scale] for u,v in obj['centers']],border=[[j*scale for j in bb] for bb in obj['border']],valid=[768,768])
            pic=pic.resize((768,768),Image.Resampling.BICUBIC)
        path=D/'train'/(name+'.png')
        if not path.exists():pic.save(path,compress_level=1)
        with Image.open(path) as ref:assert ref.tobytes()==pic.tobytes()
        a=vars(t).copy()
        r=dict(uid=name,group=GROUP[sid.split('_')[0]],side=sid,file_sha256=sha(path),rgb=hashb(pic.tobytes()),flat=False,tile=a,scale=scale,**obj)
        pp,ig,n,pad=center_grid(r)
        r.update(center_count=len(pp),masked=len(ig),collisions=n,pad_centers=pad,tokens=len(tok.encode(compact(r['boxes']),add_special_tokens=False).ids)+1)
        return r
    keep=[r for r in tr if r['tokens']<=768]
    long=[r for r in tr if r['tokens']>768]
    assert [r['uid']for r in long]==['s25_front_t023']
    for row in long:
        q=row['tile'];seen=set()
        with Image.open(D/'train'/(row['uid']+'.png')) as image:
            for x,y in itertools.product((0,320),repeat=2):
                t=SimpleNamespace(roi_x1=q['roi_x1']+x,roi_y1=q['roi_y1']+y,valid_w=448,valid_h=448)
                sub=make(image.crop((x,y,x+448,y+448)),t,row['uid']+'_x%d_y%d'%(x,y),row['side'],768/448)
                assert sub['boxes'];keep.append(sub);seen.update(sub['refs'])
        assert seen==set(row['refs']) and len(seen)==31
    # Two real empty patches replace part of the five blank slots. ID order, no model.
    candidates={}
    for sid in ('s21_front','s22_front'):
        q=next(a for a in src['sides'] if a['side_id']==sid)
        roi=next(x['roi']for x in read(W/'audit.json')['sources']if x['side']==sid)
        tiles=generate_padded_tiles_768(roi)[0]
        with Image.open(q['tif_path']) as im:
            candidates[sid]=[]
            for t in tiles:
                name=sid+'_t%03d'%t.tile_index
                if t.valid_w!=768 or t.valid_h!=768 or name in old:continue
                ob=teach(t,full[sid])
                if ob['border'] or ob['boxes']:continue
                pic=im.crop((t.roi_x1,t.roi_y1,t.roi_x2,t.roi_y2)).convert('RGB')
                arr=np.asarray(pic.convert('L'))
                if arr.std()<15 or (arr<200).mean()<.25:continue
                candidates[sid].append(t.tile_index)
                if len(candidates[sid])==1:
                    keep.append(make(pic,t,name,sid,1))
    assert len(keep)==536 and len({r['uid'] for r in keep})==536
    assert all(r['tokens']<=768 for r in keep)
    val=[r for r in read(D/'val.json') if r['uid'] in old]
    assert len(val)==64
    def sel(rows):
        gt={}
        for r in rows:
            sid=r['side'];t=r['tile']
            for x in full[sid]:
                l,u,h,d=x['bbox']
                if t['own_gx1']<=(l+h)/2<t['own_gx2'] and t['own_gy1']<=(u+d)/2<t['own_gy2']:
                    assert (sid,x['id']) not in gt
                    gt[sid,x['id']]=x
        return gt
    vgt=sel(val)
    # Diagnostic fixed positive/negative training probes, four per family.
    probes=[]
    for name in sorted({r['group']for r in keep}):
        pool=sorted([r for r in keep if r['group']==name and 'own_gx1' in r['tile']],key=lambda r:hashb(('17|'+r['uid']).encode()))
        a=[r for r in pool if r['boxes'] and sel([r])]
        b=[r for r in pool if not r['boxes']]
        probes.extend(a[:3]+(b[:1] or a[3:4]))
    assert len(probes)==16 and sel(probes)
    meta=dict(train=len(keep),train_gt=Counter(o['label'] for r in keep for o in r['boxes']),unique_train=len({(r['side'],idx)for r in keep for idx in r['refs']}),
              empty=sum(not r['boxes'] for r in keep),flat=sum(r['flat'] for r in keep),tt=max(r['tokens'] for r in keep),
              collisions=sum(r['collisions'] for r in keep),pad=sum(r['pad_centers'] for r in keep),
              blanks_replaced=candidates,valid_instances=len(vgt),val_counts=Counter(x['label']for x in vgt.values()),
              probe_count=len(probes),probe_instances=len(sel(probes)))
    print(meta,flush=True)
    for name,rows in [('fit',keep),('validation',val),('probe',probes)]:
        put(D/(name+'.json'),rows)
        if name!='fit':put(D/(name+'_input.json'),[{k:r[k]for k in ('uid','side','group','file_sha256','tile')}for r in rows])
    put(W/'corrections.json',meta)
if __name__=='__main__':finish()
