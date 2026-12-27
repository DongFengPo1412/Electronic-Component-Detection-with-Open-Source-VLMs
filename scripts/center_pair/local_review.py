"""Post-lock checks from normalized items through assignment. No selector or alternate output."""
from core import *
from crosscheck import audit,_iou
def rebuild(q):
    def axes(a,b,length,off):
        lo,hi=sorted(max(0,min(1000,z)) for z in (a,b))
        lo=lo/1000*768;hi=hi/1000*768
        if hi<=lo or (lo+hi)/2>=length:return None
        return round(off+lo,3),round(off+min(hi,length),3),round(off+(lo+hi)/2,3)
    rawrows=[];owned=[]
    for row,call in q:
        a=row['tile']
        for ix,c in enumerate(call['parsed']['items']):
            x,y,i,j=c['norm_box']
            xx=axes(x,i,a['valid_w'],a['roi_x1']);yy=axes(y,j,a['valid_h'],a['roi_y1'])
            if xx is None or yy is None:continue
            v=dict(tile_index=a['tile_index'],item_index=ix,label=c['label'],score=c['score'],bbox=[xx[0],yy[0],xx[1],yy[1]])
            rawrows.append(v)
            if not (a['own_gx1']<=xx[2]<a['own_gx2'] or (a['is_last_col'] and xx[2]==a['own_gx2'])):continue
            if not (a['own_gy1']<=yy[2]<a['own_gy2'] or (a['is_last_row'] and yy[2]==a['own_gy2'])):continue
            owned.append(v)
    out=[]
    for v in sorted(owned,key=lambda r:-r['score']):
        if all(v['label']!=r['label'] or _iou(r['bbox'],v['bbox'])<.5 for r in out):out.append(v)
    out.sort(key=lambda r:(K.index(r['label']),r['bbox'][1],r['bbox'][0]))
    return rawrows,owned,out
def main(seed):
    dest=E/f's{seed}'
    verify(dest/'outputs.lock.json',True);verify(dest/'audit.lock.json',True)
    assert sha(Path(os.environ['CP_REFERENCE']))=='438a1e6b33cab2f06af7fc5b998fb64e531f0cf13e52a34cc19e0d805babcfa5'
    ref=read(Path(os.environ['CP_REFERENCE']))['w_roi_6board']
    gt={x['side_id']:x['annotations']for x in(ref.values() if isinstance(ref,dict)else ref)}
    assert len(gt)==6 and sum(map(len,gt.values()))==583
    groups={sid:GROUP[sid.split('_')[0]]for sid in gt};private=read(dest/'scores/assignments.json')
    receipt=read(dest/'decision.json');rows=[];sumchecked=0
    for a in 'AB':
        store={}
        for step in (0,34,67,101,134):
            if a=='B'and not step:continue
            fdir=dest/'responses'/f'{a}{step}'
            for role,tag in (('probe','probe'),('val','valscreen'),('dev','panels')):
                if step!=134 and role=='dev':continue
                sub=read(D/(tag+'_input.json'))
                for board in sorted({r['side'] for r in sub}):
                    data=sorted([r for r in sub if r['side']==board],key=lambda r:r['tile']['tile_index'])
                    calls=[json.loads(x) for x in raw(fdir/f'{role}_{board}.jsonl').splitlines()]
                    assert [e['uid']for e in data]==[c['uid']for c in calls]
                    rawbox,owner,pred=rebuild(zip(data,calls))
                    rr=read(fdir/f'{role}_{board}.board')['proof']
                    assert (rawbox,owner,pred)==(rr['raw_global_boxes'],rr['midline_owned_boxes'],rr['post_nms_boxes'])
                    sumchecked+=len(calls)
                    if role!='dev':continue
                    store[board]=pred
                    truths=gt[board]
                    hit=private[f'{a}_134_dev'][board]['pairs50']
                    pi={i for i,j in hit}
                    gi={j for i,j in hit}
                    stats=Counter()
                    for i,p in enumerate(pred):
                        if i in pi:continue
                        best=max((_iou(p['bbox'],g['bbox']) for g in truths),default=0)
                        same=max((_iou(p['bbox'],g['bbox']) for g in truths if g['label']==p['label']),default=0)
                        why='occupied'if same>=.5 else 'wrong_class' if best>=.5 else 'partial' if best>0 else 'no_overlap'
                        stats['fp_'+why]+=1
                    for j,g in enumerate(truths):
                        if j in gi:continue
                        best=max((_iou(p['bbox'],g['bbox']) for p in pred),default=0)
                        same=max((_iou(p['bbox'],g['bbox']) for p in pred if g['label']==p['label']),default=0)
                        why='occupied'if same>=.5 else 'wrong_class' if best>=.5 else 'partial' if best>0 else 'no_overlap'
                        stats['fn_'+why]+=1
                    rows.append(dict(arm=a,side=board,**{k+'_'+v:stats[k+'_'+v]for k in ['fp','fn']for v in ['occupied','wrong_class','partial','no_overlap']}))
        independent=audit(gt,store,groups)
        assert independent['boards']==private[f'{a}_134_dev']
        for k,y in independent['summary'].items():assert abs(y-receipt[a][k])<1e-11
        for k in ('fp','fn'):assert sum(ct for r in rows if r['arm']==a for l,ct in r.items()if l.startswith(k+'_'))==receipt[a][k]
    assert sumchecked==1687
    csvout(dest/'errors.csv',rows)
    put(dest/'checked.json',dict(utc=utc(),from_items_through_nms=sumchecked,development_gt=583,paired_assignments_verified=True,evidence=sha(dest/'audit.lock.json'),errors=sha(dest/'errors.csv')))
    print(sumchecked,'calls verified')
if __name__=='__main__':main(int(sys.argv[1]))
