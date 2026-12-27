"""Local split screen, using exact transforms, coarse tile pHash and reciprocal local features."""
from core import *
import cv2 as cv
import numpy as np
from PIL import Image
cv.setNumThreads(3)
cv.setRNGSeed(17)
def smallhash(img):
    y=cv.resize(img,(32,32),interpolation=cv.INTER_AREA)
    v=cv.dct(y.astype('f'))[:8,:8].ravel()[1:]
    return int.from_bytes(np.packbits(v>np.median(v)).tobytes(),'big')
def grad(h):
    return cv.Sobel(h,cv.CV_32F,1,0)+cv.Sobel(h,cv.CV_32F,0,1)
def run():
    sc=read(W/'audit.json')['sources']
    src={a['side']:a['role'] for a in sc}
    dct={};flat=Counter();exact=defaultdict(list)
    for kind in ('train','val','dev'):
        ids=read(D/({'train':'fit','val':'validation'}.get(kind,kind)+'.json'))
        for r in ids:
            f=D/kind/(r['uid']+'.png')
            assert sha(f)==r['file_sha256']
            im=np.array(Image.open(f).convert('RGB'))
            assert hashb(im.tobytes())==r['rgb']
            a=(kind,r['uid'])
            if r['flat']:flat[kind]+=1;continue
            roll=[np.rot90(im,j) for j in range(4)]
            exact[min(hashb(np.ascontiguousarray(rr))for rr in roll)].append(a)
            g=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
            dct[a]=([smallhash(np.rot90(g,j))for j in range(4)],cv.resize(g,(128,128),interpolation=cv.INTER_AREA))
    ex=[ss for ss in exact.values() if len(set(e[0] for e in ss))>1]
    near=[];probes=0
    for (ka,(ha,ia)),(kb,(hb,ib)) in itertools.combinations(dct.items(),2):
        if ka[0]==kb[0]:continue
        probes+=1
        dist,idx=min(((ha[0]^h).bit_count(),j)for j,h in enumerate(hb))
        if dist>8:continue
        b=np.rot90(ib,idx)
        da,db=grad(ia),grad(b)
        corr=float(np.sum(da*db)/max(1e-6,float(np.sqrt(np.sum(da**2)*np.sum(db**2)))))
        if corr>=.75:near.append(dict(first=ka,second=kb,dist=dist,edge=corr))
    desc={};result=[]
    for sid in src:
        g=cv.imread(str(W/(sid+'.png')),0);assert g is not None
        f,d=cv.SIFT_create(nfeatures=2500).detectAndCompute(g,None)
        desc[sid]=(np.array([k.pt for k in f]),d,g.shape)
    def find(a,b):
        m=cv.BFMatcher().knnMatch(a,b,k=2)
        return {u.queryIdx:u.trainIdx for u,v in m if u.distance<.73*v.distance}
    def area(p,shape):return float(cv.contourArea(cv.convexHull(p.astype('f')))/np.prod(shape))
    for a,b in itertools.combinations(src,2):
        if src[a]==src[b]:continue
        x,s,z=desc[a];y,t,w=desc[b]
        m=find(s,t);n=find(t,s)
        pairs=[(i,j)for i,j in m.items() if n.get(j)==i]
        count=0;cov=0
        if len(pairs)>=5:
            p=np.array([x[i]for i,j in pairs]);q=np.array([y[j]for i,j in pairs])
            H,mask=cv.findHomography(p,q,cv.RANSAC,3)
            if H is not None:
                i=mask.ravel()==1;count=int(sum(i));cov=max(area(p[i],z),area(q[i],w))
        result.append(dict(a=a,b=b,mutual=len(pairs),inliers=count,hull=cov))
    alert=[r for r in result if r['inliers']>=8 or (r['inliers']>=6 and r['hull']>=.08)]
    summary=dict(originals=len(src),tile_pairs=probes,flat=dict(flat),cross_exact=ex,near=near,photo_pairs=len(result),max_inliers=max(r['inliers'] for r in result),alert=alert)
    print(compact(summary)[:1138])
    put(W/'final_overlap.json',dict(summary=summary,sift=result))
if __name__=='__main__':run()
