"""Portable audit of the Qwen3 transfer release. Standard library only.

Checks tables and deidentified two-threshold source indices. Does not run the
models, load images, or establish annotations for targets absent from a source.
"""
from pathlib import Path
import csv
import hashlib
from collections import Counter, defaultdict
from fractions import Fraction
import json

DIR = Path(__file__).resolve().parent
TABLES = DIR / 'tables'
LABELS = 'capacitor resistor inductor diode transistor ic'.split()
BASIC = ('G','K00','K10','K01','K11')
SECONDARY = ('C','D','E')

def rows(name):
    with (TABLES / (name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def check(cond, msg):
    if not cond:
        raise ValueError(msg)

def same(v,y,msg):
    if y is None:
        check(v in ('',None),msg)
    else:
        check(abs(float(v)-float(y))<=.000006,msg)

def f(num,den):
    return None if den==0 else 100*Fraction(num,den)

def group(rows, fields):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in fields)].append(r)
    return result

def validate():
    note=json.loads((DIR/'statement.json').read_text(encoding='utf8'))
    for name,digest in note['table_sha256'].items():
        check(Path(name).name==name and hashlib.sha256((TABLES/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest, 'table hash '+name)
    cells=rows('cells')
    targets=rows('positives')
    target_index=group(targets,('panel','family','photo','label'))
    check(len(group(targets,('panel','photo','object')))==len(targets),'repeated target')
    keys=('panel','family','photo','arm','label')
    check(len(group(cells,keys))==len(cells),'duplicate cells')
    check(set(r['panel'] for r in cells)==set(note['panels']) and 'regression5' in note['panels'] and set(note['panels'])<={'external','regression5'}, 'panel ID')
    for key,rr in group(cells,('panel','family','photo')).items():
        arms=BASIC if key[0]=='external' else BASIC+SECONDARY
        check({(c['arm'],c['label']) for c in rr}=={(a,b) for a in arms for b in LABELS},'partial grid')
        for c in rr:
            b=target_index[key+(c['label'],)]
            check(len(b)==int(c['gt']),'GT denominator')
            check(all(t[c['arm']] in ('0','1') for t in b),'target status')
            check(sum(int(t[c['arm']]) for t in b)==int(c['tp']),'target hit disagreement')
            check(int(c['tp'])<=min(int(c['gt']),int(c['pred'])) and int(c['tp75'])<=min(int(c['gt']),int(c['pred'])),'impossible hits')
    for table,unit in [('totals',()),('by_photo',('photo',)),('by_family',('family',)),('by_label',('label',))]:
        attrs=('panel','arm')+unit
        groups=group(cells,attrs)
        check(len(groups)==len(rows(table))==len(group(rows(table),attrs)),table+' size')
        for r in rows(table):
            sub=groups[tuple(r[x] for x in attrs)]
            check(bool(sub),table+' missing cell')
            sums={k:sum(int(s[k]) for s in sub) for k in ['gt','pred','tp','tp75','geo','covered']}
            for k,v in sums.items():same(r[k],v,k)
            gt=sums['gt']; pred=sums['pred']; tp=sums['tp']
            for k in ('gt','tp'):same(r['rare_'+k],sum(int(s[k]) for s in sub if s['label'] in ('diode','inductor','transistor')),k)
            same(r['recall_pct'],f(tp,gt),'recall')
            same(r['recall75_pct'],f(sums['tp75'],gt),'recall75')
            if r['panel']=='external':
                check(all(r[k]=='' for k in ['fp','fn','micro_f1_pct','f1_75_pct','macro6_pct','precision_pct','sae','mae','positive_cells','positive_exact','box_exact','absent_fp_cells']), 'unsupported full-coverage claim')
                continue
            same(r['fp'],pred-tp,'FP')
            same(r['fn'],gt-tp,'FN')
            same(r['micro_f1_pct'],f(2*tp,gt+pred),'F1')
            same(r['precision_pct'],f(tp,pred),'precision')
            same(r['f1_75_pct'],f(2*sums['tp75'],gt+pred),'F1@75')
            cs=group(sub,('label',))
            score=[]
            for vs in cs.values():
                g,p,t=[sum(int(s[k]) for s in vs) for k in ('gt','pred','tp')]
                if g:score.append(f(2*t,g+p))
            same(r['macro6_pct'],sum(score)/6 if len(score)==6 else None,'macro6')
            err=sum(abs(int(v['gt'])-int(v['pred'])) for v in sub)
            same(r['sae'],err,'SAE')
            same(r['mae'],err/len(sub),'MAE')
            pos=[q for q in sub if int(q['gt'])]
            same(r['positive_cells'],len(pos),'positive')
            same(r['positive_exact'],sum(x['gt']==x['pred'] for x in pos),'exact')
            same(r['box_exact'],sum(x['gt']==x['pred']==x['tp'] for x in pos),'perfect')
            same(r['absent_fp_cells'],sum(not int(x['gt']) and int(x['pred'])>0 for x in sub),'absent')
    for r in rows('changes'):
        subset=[t for t in targets if t['panel']==r['panel'] and (r['unit']=='all' or t[r['unit']]==r['name'])]
        states=Counter((t[r['before']],t[r['after']]) for t in subset)
        check(len(subset)==int(r['gt']),'paired denominator')
        for label,code in [('retained','11'),('gained','01'),('lost','10'),('neither','00')]:
            check(states[tuple(code)]==int(r[label]),label)
    for r in rows('sensitivity'):
        def extract(v):
            tmp=[s for s in cells if s['panel']==r['panel'] and s['arm']==v and s['family']!=r['omit']]
            return [sum(int(s[k]) for s in tmp) for k in ('tp','gt','pred')]+[sum(abs(int(s['gt'])-int(s['pred'])) for s in tmp)]
        a,b,n,x=extract(r['reference']); c,d,m,y=extract(r['review'])
        check(b==d==int(r['gt']),'exclusion denominators')
        same(r['net_hit'],c-a,'net')
        same(r['recall_pp'],f(c-a,d),'delta recall')
        valid=r['panel']!='external'
        same(r['delta_sae'],y-x if valid else None,'delta SAE')
        same(r['micro_f1_pp'],f(2*c,d+m)-f(2*a,b+n) if valid else None,'delta F1')
    for r in rows('actions'):
        check(int(r['initial'])==int(r['kept'])+int(r['background'])+int(r['nms']),'action conservation')
    check(note['protocol_sha256']==hashlib.sha256((DIR/'DESIGN.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'design bytes')
    lines=(DIR/'DESIGN.md').read_text(encoding='utf8').splitlines(keepends=True)
    for i in note['design_trailing_space_lines']:
        lines[i-1]=lines[i-1].rstrip('\n')+' \n'
    check(hashlib.sha256(''.join(lines).encode('utf8')).hexdigest()==note['frozen_design_sha256'],'original protocol digest')
    src=DIR.parents[2]/'scripts'/'qwen3_transfer'
    for k,d in note['code_sha256'].items():
        check(Path(k).name==k and hashlib.sha256((src/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==d,'program '+k)
    tile=src.parent/'phase1_rounds'/'round107-110'/'dslr_tiling_r69.py'
    check(hashlib.sha256(tile.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==note['tiling_sha256'],'grid and parsing code')
    check(hashlib.sha256((DIR/'transitions.svg').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==note['visual_summary_sha256'],'paired diagram')
    check(note['independent_confirmation']=='not_run' and note['external_admissions']==0 and note['panels']==['regression5'],'scope')
    check(len(cells)==240 and len(targets)==80,'expected sample')
    check(Counter((t['source'],t['reason']) for t in rows('eligibility'))==Counter({('PCB-MC','matched'):18,('PCB-MC','borderline_quarantine'):14,('Boards-in-the-Wild','matched'):2,('Boards-in-the-Wild','borderline_quarantine'):3}),'screening counts')
    changes={(t['photo'],t['object']):('lost' if t['G']=='1' else 'gained',t['label']) for t in targets if t['G']!=t['K11']}
    tab=rows('changed_targets')
    check(len(changes)==len(tab)==15,'transition count')
    check({(t['photo'],t['object']):(t['outcome'],t['truth']) for t in tab}==changes,'transition identities')
    check(sum(t['outcome']=='lost' and t['photo']=='R01' and t['decision']=='background' for t in tab)==14,'background attribution')
    for arm in ('G','C','E','v6','v8'):
        check(sum(int(q['views']) for q in rows('timing') if q['phase']==arm)==note['n_jobs'][arm],'request accounting')
    check(note['readbacks_utc']['inputs'] < note['started'] < note['ended'] < note['sealed_private_manifests']['predictions']['utc'] < note['readbacks_utc']['predictions'] < note['scored'] < note['audit']['utc'],'locking order')
    return len(cells),len(targets)

if __name__=='__main__':
    c,t=validate()
    print('Verified %d class cells and %d labeled objects.'%(c,t))
    for r in rows('totals'):
        if r['arm'] in ('G','K11','C','D','E'):
            print(r['panel'],r['arm'],'hits',r['tp']+'/'+r['gt'],'recall',r['recall_pct'],'F1',r['micro_f1_pct'] or 'N/A')
