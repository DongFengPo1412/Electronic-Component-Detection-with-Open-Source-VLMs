"""Open the reserved development labels only after both endpoints and all monitors are sealed."""
from core import *
from metrics import *
from prepare import labels
from crosscheck import audit
from dslr_tiling_r69 import parse_qwen3_json_output,reconstruct_board_from_tile_preds,TileSpec
def source_truth():
    src=read(W/'private.json')['sides'];checks={r['side']:r['csv'] for r in read(W/'audit.json')['sources']}
    real={}
    for x in src:
        if ROLE[x['board_id']]!='dev':continue
        assert sha(x['csv_path'])==checks[x['side_id']]
        g,dup=labels(x);assert not dup
        real[x['side_id']]=g
    assert len(real)==6 and sum(map(len,real.values()))==583
    # Compare to the previously used reference. No other board is read.
    f=Path(os.environ['CP_REFERENCE'])
    assert sha(f)=='438a1e6b33cab2f06af7fc5b998fb64e531f0cf13e52a34cc19e0d805babcfa5'
    ref=read(f)['w_roi_6board']
    data={x['side_id']:x['annotations'] for x in (ref.values() if isinstance(ref,dict) else ref)}
    assert set(data)==set(real)
    items=lambda rows:[(r['label'],tuple(r['bbox'])) for r in rows]
    for sid in data:assert items(real[sid])==items(data[sid]),sid
    return real
def truths(role,rows):
    if role=='dev':return source_truth()
    ref=read(D/'nondev.json');ans={}
    for s in sorted({r['side']for r in rows}):
        specs=[TileSpec(**r['tile']) for r in rows if r['side']==s];a=[]
        for ob in ref[s]:
            x,y,u,v=ob['bbox'];cx=(x+u)/2;cy=(y+v)/2
            n=sum(t.own_gx1<=cx<t.own_gx2 and t.own_gy1<=cy<t.own_gy2 for t in specs)
            assert n<=1
            if n:a.append(ob)
        ans[s]=a
    assert sum(map(len,ans.values()))=={'probe':60,'val':91}[role]
    return ans
def compare_independent(gt,p,fam,res,rows,sm):
    ext=audit(gt,p,fam)
    assert ext['boards']==res
    for k,v in ext['summary'].items():assert abs(v-sm[k])<1e-12,(k,v,sm)
    for k in set(fam.values()):
        assert abs(float(fscore(slice_rows(rows,k)))-ext['families'][k])<1e-12
        assert abs(float(fscore(slice_rows(rows,k,True)))-ext['omit'][k])<1e-12
def evaluate(seed):
    folder=E/f's{seed}'
    verify(folder/'outputs.lock.json',True);verify(folder/'predict.lock.json',True);verify(E/'train.lock.json',True)
    rp=folder/'responses';target=folder/'scores'
    assert not target.exists()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(Path(read(W/'model.json')['base'])/'tokenizer.json'))
    data={k:read(D/(v+'_input.json')) for k,v in [('probe','probe'),('val','valscreen'),('dev','panels')]}
    gold={k:truths(k,v) for k,v in data.items()}
    detail={};streams=[];allrows=[];tot=[];perboard=[];flags=[];costs=[];pair_rows=[];micro={};ends={};firstuse=[]
    marks=(0,34,67,101,134)
    for a in 'AB':
        seen={}
        ups=[json.loads(l)for l in raw(D/'runs'/f'{seed}{a}'/'updates.jsonl').splitlines()]
        for r in ups:
            for name in r['ids']:seen.setdefault(name,r['step'])
        for r in data['probe']:
            firstuse.append(dict(arm=a,probe=r['uid'],first_step=seen[r['uid']]))
        for step in marks:
            name=(a if step else 'A')+str(step)
            for role in (('probe','val','dev')if step==134 else ('probe','val')):
                gt=gold[role];fam={s:GROUP[s.split('_')[0]] for s in gt};pred={};logs=[]
                for s in sorted(gt):
                    f=rp/name/f'{role}_{s}.jsonl'
                    b=read(f.with_suffix('.board'))
                    assert b['hash']==sha(f)
                    y=[json.loads(r)for r in raw(f).splitlines()]
                    q=sorted([r for r in data[role] if r['side']==s],key=lambda r:r['tile']['tile_index'])
                    assert [r['uid']for r in q]==[r['uid']for r in y]
                    items={};specs=[]
                    for r,o in zip(q,y):
                        t=TileSpec(**r['tile']);specs.append(t)
                        clean=tok.decode(o['ids'],skip_special_tokens=True)
                        assert clean==o['clean'],(o['uid'],repr(clean[-80:]),repr(o['clean'][-80:]))
                        parse=parse_qwen3_json_output(clean,stopped_cleanly=o['eos'])
                        assert parse==o['parsed']
                        items[t.tile_index]=parse['items']
                        ann=sum(t.own_gx1<=(ob['bbox'][0]+ob['bbox'][2])/2<t.own_gx2 and t.own_gy1<=(ob['bbox'][1]+ob['bbox'][3])/2<t.own_gy2 for ob in gt[s])
                        logs.append(dict(arm=a,step=step,role=role,board=s,tile=t.tile_index,tokens=len(o['ids']),truncated=int(not o['eos']),status=parse['parse_status'],objects=len(parse['items']),core_gt=ann))
                    proof=reconstruct_board_from_tile_preds(specs,items,iou_thresh=.5)
                    assert proof==b['proof']
                    pred[s]=proof['post_nms_boxes']
                    costs.append(dict(arm=a,step=step,role=role,board=s,count=len(q),elapsed=b['new_wall'],generate=b['generate'],call_time=b['call_time'],previous=b['prev'],peak_mib=b['peak_mib'],shared_zero=int(step==0 and a=='B'),**proof['counts']))
                result,rows=per_board(gt,pred,fam)
                sm=summary(rows,sum(r['capacity']for r in result.values()))
                assert sum(r['core_gt']for r in logs)==sm['gt']
                compare_independent(gt,pred,fam,result,rows,sm)
                key=dict(arm=a,step=step,role=role)
                tag=f'{a}_{step}_{role}';detail[tag]=result
                streams+=logs
                allrows.extend([{**key,**z} for z in rows])
                micro[a,step,role]=fscore(rows)
                tot.append(dict(**key,**sm,calls=len(logs),truncated=sum(x['truncated']for x in logs),invalid=sum(x['status']=='parse_fail'for x in logs),wrong_empty=sum(x['status']=='explicit_empty'and x['core_gt']>0 for x in logs),tokens=sum(x['tokens']for x in logs),shared_zero=int(step==0 and a=='B'),probe_seen=sum(seen[r['uid']]<=step for r in data['probe'])if role=='probe' else ''))
                if role=='dev':
                    ends[a]=(rows,result,sm)
                    for s in sorted(gt):
                        sub=[r for r in rows if r['board']==s]
                        perboard.append(dict(board=s,group=fam[s],arm=a,**summary(sub,result[s]['capacity'])))
    check={a:training_flags(*[[micro[a,i,role]for i in marks] for role in ['probe','val']])for a in 'AB'}
    verdict17=verdict(ends['A'][0],ends['B'][0],ends['A'][2]['capacity'],ends['B'][2]['capacity'])
    verdict17['monitor']=check
    for s,g in sorted(gold['dev'].items()):
        mapping={k:{j:i for i,j in ends[k][1][s]['pairs50']} for k in 'AB'}
        for j,ob in enumerate(g):
            x,y,u,v=ob['bbox'];size=math.sqrt((u-x)*(v-y));band='small' if size<48 else 'medium'if size<96 else 'large'
            status=('retained'if j in mapping['A'] else 'gained') if j in mapping['B'] else ('lost' if j in mapping['A'] else 'missed')
            pair_rows.append(dict(board=s,ordinal=j,label=ob['label'],band=band,A=mapping['A'].get(j,''),B=mapping['B'].get(j,''),status=status))
    transitions=Counter(r['status']for r in pair_rows)
    assert transitions['retained']+transitions['gained']==ends['B'][2]['tp'] and transitions['retained']+transitions['lost']==ends['A'][2]['tp']
    verdict17.update(transitions=transitions,seed=seed)
    put(folder/'decision.json',verdict17)
    put(target/'assignments.json',detail)
    for file,objs in [('calls',streams),('cells',allrows),('transitions',pair_rows),('board',perboard),('timing',costs),('totals',tot),('probe_use',firstuse)]:csvout(target/(file+'.csv'),objs)
    seal(folder/'audit.lock.json',[folder/'decision.json']+list(target.glob('*')),pre=sha(folder/'outputs.lock.json'),matched_twice=True)
    print(compact(verdict17))
if __name__=='__main__':evaluate(int(sys.argv[1]))
