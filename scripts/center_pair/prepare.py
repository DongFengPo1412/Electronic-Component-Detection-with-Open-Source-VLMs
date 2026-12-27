"""Reconstruct selected historical tiles from full images. Does not parse development labels."""
from core import *
import numpy as np
from PIL import Image
from dataclasses import asdict
import cv2
from tokenizers import Tokenizer
import dslr_tiling_r69 as til
CATS={'capacitors':'capacitor','resistors':'resistor','inductors':'inductor','diodes':'diode','transistors':'transistor','ICs':'ic'}
def labels(r):
    a=[];dup=[];seen=set()
    for i,x in enumerate(table(r['csv_path']),1):
        if x['component_type'] not in CATS:continue
        key=CATS[x['component_type']];b=json.loads(x['component_location']);assert b['name']=='rect'
        xx=b['x'];yy=b['y'];bb=[xx,yy,xx+b['width'],yy+b['height']]
        assert 0<=xx<bb[2]<=r['wh'][0] and 0<=yy<bb[3]<=r['wh'][1]
        ky=(key,*bb)
        if ky in seen:dup.append([i,key,bb]);continue
        assert not any(bb==g['bbox'] for g in a)
        seen.add(ky);a.append(dict(label=key,bbox=bb,id=i))
    assert len(a)+len(dup)==r['gt_6class_total']
    return a,dup
def teach(tile,ann):
    x,y=tile.roi_x1,tile.roi_y1
    border=[];sel=[]
    for a in ann:
        u,v,i,j=a['bbox'];b=[max(0,u-x),max(0,v-y),min(tile.valid_w,i-x),min(tile.valid_h,j-y)]
        l,t,r,d=b
        if l>=r or t>=d:continue
        cx=(u+i)/2-x;cy=(v+j)/2-y
        if 10*(r-l)*(d-t)<7*(i-u)*(j-v) or not(0<=cx<tile.valid_w and 0<=cy<tile.valid_h):border.append(b);continue
        z=[round(s/768*1000) for s in b]
        assert z[0]<z[2] and z[1]<z[3]
        sel.append((z,a['label'],[cx,cy],a['id']))
    sel.sort(key=lambda q:(q[0][1],q[0][0],q[1]))
    return dict(boxes=[{'bbox_2d':u,'label':v} for u,v,_,_ in sel],centers=[e[2] for e in sel],refs=[e[3] for e in sel],border=border,valid=[tile.valid_w,tile.valid_h])
def samewrite(f,obj):
    if not f.exists():put(f,obj)
    else:assert read(f)==obj
def main():
    cf=read(W/'private.json');rows=cf['sides']
    assert len(rows)==25 and set(r['board_id'] for r in rows)==set(ROLE)
    old=cf['train600']
    assert sha(old)=='ee97af3db18294362d9dbf8ce95ccf344fc00e4466dd986856d31bd53e0d4b81'
    z=read(old)['rows'];selected={q['id']:q for q in z};assert len(selected)==600
    assert len({item['prompt'] for item in z})==1
    assert all(Path(p).parent==Path(cf['base']) and sha(p)==h for p,h in cf['weights'].items())
    assert cf['weights'][str(Path(cf['base'])/'model.safetensors')]=='7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0'
    enc=Tokenizer.from_file(str(Path(cf['base'])/'tokenizer.json'))
    dev={x['side_id']+('_t%03d'%int(x['tile_index'])):x for x in table(cf['r108']) if x['mode']=='T' and x['side_id'] in {r['side_id'] for r in rows if ROLE[r['board_id']]=='dev'}}
    assert len(dev)==506
    D.mkdir(parents=True,exist_ok=True)
    checks=[];groups={};changes=[];kept=set();truth={};issues=[];public=[]
    data={'train':[],'val':[],'dev':[]}
    for r in sorted(rows,key=lambda x:x['side_id']):
        b=r['board_id'];s=r['side_id'];role=ROLE[b]
        assert s.split('_')[0]==b and s==Path(r['csv_path']).stem==Path(r['tif_path']).stem
        if role!='dev':assert r['r68_role']=='train_pool'
        else:assert s==b+'_front'
        groups.setdefault(r['family_id'],set()).add(role);assert len(groups[r['family_id']])==1
        folder=D/role;folder.mkdir(exist_ok=True)
        if role!='dev':
            gt,dups=labels(r);truth[s]=gt;issues+= [[s,*u] for u in dups]
        p=Path(r['tif_path'])
        with Image.open(p) as ff:
            assert list(ff.size)==r['wh'] and ff.getexif().get(274,1)==1
            im=ff.convert('RGB')
        a=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY)
        mask=np.asarray(im).min(2)<248
        xx=np.where(mask.any(0))[0];yy=np.where(mask.any(1))[0]
        roi=[max(0,int(xx.min())-32),max(0,int(yy.min())-32),min(im.width,int(xx.max())+33),min(im.height,int(yy.max())+33)]
        thumb=np.asarray(im.crop(roi).resize((1400,round(1400*(roi[3]-roi[1])/(roi[2]-roi[0])))))
        assert cv2.imwrite(str(W/(s+'.png')),cv2.cvtColor(thumb,cv2.COLOR_RGB2BGR))
        check=dict(side=s,role=role,group=GROUP[b],source=sha(p),pixels=hashb(im.tobytes()),csv=sha(r['csv_path']),roi=roi)
        checks.append(check)
        tiles,stride=til.generate_padded_tiles_768(roi);assert stride==614
        orig_n=orig_rows=0;start=len(data[role])
        for tt in tiles:
            uid=s+'_t%03d'%tt.tile_index
            if role=='train' and uid not in selected:continue
            tile=til.render_tile_image(im,tt)
            hx=hashb(tile.tobytes());f=folder/(uid+'.png')
            if role!='dev' and uid in selected:
                rec=selected[uid]
                assert rec['board_id']==b and rec['family_id']==r['family_id']
                assert uid not in kept;kept.add(uid);orig_n+=1;orig_rows+=len(rec['boxes'])
                with Image.open(rec['image_path']) as oo:assert hashb(oo.convert('RGB').tobytes())==hx,uid
            if role=='dev':
                assert uid in dev
                for k,zz in asdict(tt).items():
                    if k in dev[uid]:assert str(zz)==dev[uid][k] or float(zz)==float(dev[uid][k]),(uid,k,zz,dev[uid][k])
            lo,hi=tile.crop((0,0,tt.valid_w,tt.valid_h)).convert('L').getextrema()
            flat=lo==hi
            row=dict(uid=uid,side=s,group=GROUP[b],rgb=hx,tile=asdict(tt),flat=flat)
            if role=='train':
                obj=teach(tt,gt);bxs=obj['boxes']
                assert bxs or not obj['border'],uid
                before=selected[uid]['boxes']
                if bxs!=before:changes.append((uid,len(before),len(bxs),Counter(u['label'] for u in before),Counter(u['label'] for u in bxs)))
                if flat:assert not bxs;continue
                row.update(obj);pos,neg,collisions,pad=center_grid(row)
                row.update(center_count=len(pos),masked=len(neg),collisions=collisions,pad_centers=pad,tokens=len(enc.encode(compact(bxs),add_special_tokens=False).ids)+1)
            if not f.exists():tile.save(f,compress_level=1)
            else:
                with Image.open(f) as oo:assert hx==hashb(oo.convert('RGB').tobytes())
            row['file_sha256']=sha(f)
            if role=='dev' and row['file_sha256']!=dev[uid]['sha256']:
                folder0=Path(cf['dev_source'][s])
                ref=folder0/((s+'_tile_%03d.png'%tt.tile_index) if s=='s20_front' else (uid+'.png'))
                assert sha(ref)==dev[uid]['sha256'],uid
                with Image.open(ref) as oo:assert hashb(oo.convert('RGB').tobytes())==hx,uid
            data[role].append(row)
        added=len(data[role])-start
        print(s,role,orig_n,added,flush=True)
        public.append(dict(side=s,role=role,family=GROUP[b],historical_tiles=orig_n,historical_rows=orig_rows,tiles=added,unique_source_rows=len(gt) if role!='dev' else '',duplicate_source_rows=len(dups) if role!='dev' else '',flat=sum(r0['flat'] for r0 in data[role][start:])))
    assert set(selected)==kept
    assert {role:len(set(r['group'] for r in rr)) for role,rr in data.items()}=={'train':4,'val':3,'dev':4}
    assert len(data['dev'])==506 and len(checks)==len({a['pixels']for a in checks})
    assert sum(r['historical_tiles'] for r in public if r['role']=='val')==64
    ct=Counter(x['label'] for r in data['train'] for x in r['boxes'])
    summary=dict(counts=ct,removed=issues,changes=changes,val=Counter(x['label'] for k0,gs in truth.items() if ROLE[k0.split('_')[0]]=='val' for x in gs),train=len(data['train']),empty=sum(not r['boxes'] for r in data['train']),valtiles=len(data['val']),max_tokens=max(r['tokens'] for r in data['train']),collisions=sum(r['collisions'] for r in data['train']),pad_centers=sum(r['pad_centers'] for r in data['train']))
    print(compact(summary)[:1480],flush=True)
    for k0,rr in data.items():samewrite(D/(k0+'.json'),rr)
    samewrite(D/'nondev.json',truth);samewrite(W/'audit.json',dict(summary=summary,sources=checks,by_side=public))
    samewrite(W/'model.json',dict(base=cf['base'],prompt=z[0]['prompt'],weights=cf['weights']))
if __name__=='__main__':main()
