"""Experiment-local, offline I/O. CP_ROOT and CP_DATA are absolute directories."""
from pathlib import Path
import os, json, hashlib, csv, time, math, sys, datetime, collections, itertools
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get("CP_ROOT",HERE.parent)).resolve()
D=Path(os.environ.get("CP_DATA",W/'data')).resolve()
E=Path(os.environ.get("CP_RESULT",W/'results')).resolve()
K=('capacitor','resistor','inductor','diode','transistor','ic')
RARE=set(K[2:5])
FAMS={'train':((14,15),(21,22),(25,),(26,)),'val':((8,),(18,),(27,)),'dev':((1,2,3),(4,),(20,),(30,))}
ROLE={'s'+str(n):k for k,ff in FAMS.items() for g in ff for n in g}
GROUP={'s'+str(n):'+'.join('s'+str(i) for i in g) for ff in FAMS.values() for g in ff for n in g}
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def raw(p):return Path(p).read_text(encoding='utf-8-sig')
def read(p):return json.loads(raw(p))
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def table(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
def hashb(b):return hashlib.sha256(b).hexdigest()
def put(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n') as fd:fd.write(compact(x)+'\n')
def csvout(p,rows):
    assert rows
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def seal(p,files,**kw):
    files=list(map(Path,files));assert files and len(files)==len(set(files))
    put(p,dict(utc=utc(),files={str(f):sha(f) for f in sorted(files)},**kw))
    verify(p);put(p.with_suffix('.ok'),dict(verified=utc(),sha256=sha(p)))
    print("SEALED",p.name,len(files),sha(p),flush=True)
def verify(p,receipt=False):
    if receipt:assert read(p.with_suffix('.ok'))['sha256']==sha(p)
    obj=read(p)
    for k,d in obj['files'].items():assert sha(k)==d,k
    return obj
def in_grid(box,grid):
    """Inputs are continuous coordinates in the square 768 pixel tile."""
    x1,y1,x2,y2=box
    return [y*grid+x for y in range(max(0,int(y1*grid/768)),min(grid,math.ceil(y2*grid/768)))
            for x in range(max(0,int(x1*grid/768)),min(grid,math.ceil(x2*grid/768)))]
def center_grid(row,grid=24):
    pos=[];blocked=set()
    for i in range(grid*grid):
        if (i%grid+1)*768>row['valid'][0]*grid or (i//grid+1)*768>row['valid'][1]*grid:blocked.add(i)
    for bb in row['border']:blocked.update(in_grid(bb,grid))
    for x,y in row['centers']:
        assert 0<=x<row['valid'][0] and 0<=y<row['valid'][1]
        pos.append(int(y*grid//768)*grid+int(x*grid//768))
    # A positive wins over another target's border. Never supervise a cell containing padding.
    pad={i for i in set(pos) if (i%grid+1)*768>row['valid'][0]*grid or (i//grid+1)*768>row['valid'][1]*grid}
    return sorted(set(pos)-pad),sorted((blocked-set(pos))|pad),len(pos)-len(set(pos)),len(pad)
