from core import *
import platform,statistics,traceback
import importlib.metadata as md
def stable(seed):
    allsteps=[]
    for arm in 'AB':
        path=D/'runs'/f'{seed}{arm}'
        z=[json.loads(l)for l in raw(path/'updates.jsonl').splitlines()]
        assert len(z)==134
        step=[]
        for v in z:
            gn=v['gradnorm'];hh=v['head'];ln=math.sqrt(max(0.,gn**2-hh**2))
            assert 0<=hh<=gn
            # Exact ratio of the two possible global clipping multipliers (up to fp precision).
            full=min(1.,1./(gn+1e-6));without=min(1.,1./(ln+1e-6))
            ratio=hh/gn;extra=1-full/without
            step.append(dict(arm=arm,step=v['step'],global_norm=gn,readout_norm=hh,merger_norm=v['merger'],ratio=ratio,extra_shrink=extra,clip=int(full<1),lr=v['lr'],ce=statistics.mean(x[0]for x in v['loss']),bce=statistics.mean(x[1] for x in v['loss']),peak_mib=v['peak_mib']))
        allsteps+=step
        print(arm,sum(s['clip']for s in step),statistics.mean(s['extra_shrink']for s in step),max(s['extra_shrink']for s in step))
    csvout(E/f's{seed}'/'clipping.csv',allsteps)
if __name__=='__main__':stable(int(sys.argv[1]))
