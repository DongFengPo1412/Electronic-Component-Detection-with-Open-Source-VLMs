from core import *
import cv2 as cv
import numpy as np
from PIL import Image
from prepare import teach
from dslr_tiling_r69 import generate_padded_tiles_768
cv.setNumThreads(3);cv.setRNGSeed(17)
v=read(W/'overlap.json')['summary']['alert']
def get(folder):
    im=cv.imread(str(W/(folder+'.png')),cv.IMREAD_GRAYSCALE)
    key,d=cv.SIFT_create(nfeatures=4000).detectAndCompute(im,None)
    return im,np.float32([k.pt for k in key]),d
def find(a,b):
    m=cv.BFMatcher().knnMatch(a,b,k=2)
    return {u.queryIdx:u.trainIdx for u,v in m if u.distance<.75*v.distance}
def sht(im):
    scale=min(400/im.shape[1],215/im.shape[0])
    tmp=cv.resize(im,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    out=np.ones((226,413),dtype='uint8')*246;out[5:5+tmp.shape[0],5:5+tmp.shape[1]]=tmp;return out
proof=[];vis=[]
for h in v+[dict(a='s21_front',b='s22_front')]:
    a,b=h['a'],h['b']
    f,x,s=get(a);g,y,t=get(b);m=find(s,t);n=find(t,s)
    ij=[(i,j) for i,j in m.items() if n.get(j)==i]
    p=np.float32([x[i]for i,j in ij]);q=np.float32([y[j]for i,j in ij])
    def spread(p):
        if len(p)<3:return 0.
        return float(cv.contourArea(cv.convexHull(p))/1e6)
    def align(p,q):
        if len(p)<3:return (0,0,0)
        mx,mask=cv.estimateAffinePartial2D(p,q,method=cv.RANSAC,ransacReprojThreshold=4,maxIters=5000)
        if mx is None:return (0,0,0)
        flag=mask.ravel()==1;return (int(sum(flag)),spread(p[flag]),spread(q[flag]))
    res=dict(a=a,b=b,mutual=len(ij),forward=align(p,q),reverse=align(q,p),flipped=align(p*np.float32([-1.,1.]),q))
    print(res);proof.append(res);vis.append(np.hstack([sht(f),sht(g)]))
cv.imwrite(str(W/'layout_screen.png'),np.vstack(vis));put(W/'alignment.json',proof)
ch=read(W/'audit.json')
old={x['id'] for x in read(read(W/'private.json')['train600'])['rows']}
ret={}
for sid in ['s21_front','s22_front']:
    roi=next(r['roi'] for r in ch['sources'] if r['side']==sid)
    file=next(r['tif_path'] for r in read(W/'private.json')['sides'] if r['side_id']==sid)
    im=Image.open(file).convert('L');avail=[]
    for t in generate_padded_tiles_768(roi)[0]:
        if t.valid_w!=768 or t.valid_h!=768 or sid+'_t%03d'%t.tile_index in old:continue
        det=teach(t,read(D/'nondev.json')[sid])
        if det['border'] or det['boxes']:continue
        tile=np.asarray(im.crop((t.roi_x1,t.roi_y1,t.roi_x2,t.roi_y2)))
        if tile.std()>=15 and (tile<200).mean()>=.25:avail.append(t.tile_index)
    print(sid,avail);ret[sid]=avail
put(W/'backgrounds.json',ret)
