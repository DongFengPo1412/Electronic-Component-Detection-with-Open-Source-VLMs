"""Independent read of permitted fitting/monitoring material, no GPU, no development annotations."""
from core import *
from PIL import Image
from decimal import Decimal
def run():
    src=read(W/'private.json')
    t=read(D/'fit.json')
    cfg={x['side_id']:x for x in src['sides']}
    check={x['side']:x for x in read(W/'audit.json')['sources']}
    labels={};dups=[]
    for side,rec in cfg.items():
        if ROLE[rec['board_id']]=='dev':continue
        f=Path(rec['csv_path']);assert sha(f)==check[side]['csv']
        used={}
        for n,r in enumerate(table(f),1):
            c=r['component_type'][:-1].lower()
            if c not in K:continue
            a=json.loads(r['component_location'])
            z=tuple(a[name]for name in ('x','y','width','height'))
            if z in used:
                assert used[z][0]==c
                dups.append([side,n,c])
            else:used[z]=(c,n)
        labels[side]=used
    assert len(dups)==5
    hist=read(src['train600'])['rows']
    ref={x['id']:x for x in hist}
    panels=read(D/'valscreen_input.json')
    ev=read(D/'panels_input.json')
    pools=[{x['side'].split('_')[0]for x in rows} for rows in (t,panels,ev)]
    assert all((p.isdisjoint(q) and {GROUP[b]for b in p}.isdisjoint({GROUP[b]for b in q}))for p,q in itertools.combinations(pools,2))
    tables=defaultdict(set);unique=set();cs=Counter();count=0
    for r in t:
        tile=r['tile'];s=r['side'];ox=tile['roi_x1'];oy=tile['roi_y1']
        dense='_x' in r['uid'];width=448 if dense else 768
        assert width==448 or tile['tile_size']==768
        assert sha(D/'train'/(r['uid']+'.png'))==r['file_sha256']
        if not dense and r['uid'] in ref:
            with Image.open(ref[r['uid']]['image_path'])as im:
                assert hashb(im.convert('RGB').tobytes())==r['rgb']
        if dense:
            q=r['uid'].split('_')
            dx,dy=int(q[-2][1:]),int(q[-1][1:])
            f=D/'train'/'s25_front_t023.png'
            with Image.open(f)as im:assert hashb(im.crop((dx,dy,dx+448,dy+448)).resize((768,768),Image.Resampling.BICUBIC).tobytes())==r['rgb']
        targets={};masked=[]
        for (x,y,w,h),(c,gid) in labels[s].items():
            left,top=x-ox,y-oy
            u,v=max(left,0),max(top,0)
            i,j=min(left+w,width),min(top+h,width)
            if u>=i or v>=j:continue
            if (i-u)*(j-v)*10 < 7*w*h:
                masked.append([u,v,i,j]);continue
            loc=[round(Fraction(p*1000,width)) for p in [u,v,i,j]]
            targets[gid]=(c,loc,[(left+w/2)*768/width,(top+h/2)*768/width])
            tables[s].add(gid)
            if dense:unique.add(gid)
        assert set(targets)==set(r['refs']) and len(r['refs'])==len(r['boxes'])==len(r['centers'])
        assert len(masked)==len(r['border'])
        for old,now in zip(masked,r['border']):
            assert all(abs(o*768/width-n)<1e-8 for o,n in zip(old,now))
        for g,box,center in zip(r['refs'],r['boxes'],r['centers']):
            kind,coords,xy=targets[g]
            assert (kind,coords)==(box['label'],box['bbox_2d']),(s,g,kind,coords,box)
            assert max(abs(i-j) for i,j in zip(center,xy))<1e-8
            cs[kind]+=1;count+=1
    vset=defaultdict(set);vcount=Counter()
    for r in panels:
        sid=r['side'];a=r['tile']
        for (x,y,w,h),(c,gid) in labels[sid].items():
            if 2*a['own_gx1']<=2*x+w<2*a['own_gx2'] and 2*a['own_gy1']<=2*y+h<2*a['own_gy2']:
                assert gid not in vset[sid];vset[sid].add(gid);vcount[c]+=1
    assert len(unique)==31 and count==2310 and sum(map(len,tables.values()))==1740
    assert vcount==Counter(capacitor=41,resistor=34,ic=6,diode=2,inductor=4,transistor=4)
    print('checked',cs,vcount,dups,len(unique))
    put(W/'source_verify.json',dict(utc=utc(),train=cs,validation=vcount,dense_unique=len(unique),dups=dups,train_distinct={k:len(v)for k,v in tables.items()}))
if __name__=='__main__':
    from fractions import Fraction
    run()
