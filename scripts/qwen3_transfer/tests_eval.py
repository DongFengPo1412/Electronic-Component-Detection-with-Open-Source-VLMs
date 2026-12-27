from measures import *
from verify_match import verify_matches
def box(k,l,x,w):return dict(id=k,label=l,bbox=[x,0,x+w,10])
def test_matching():
    g=[box('a','ic',0,8),box('b','ic',0,8),box('d','diode',20,8)]
    p=[box(1,'ic',0,4),box(2,'ic',0,6),box(3,'ic',0,8),box(4,'ic',20,8)]
    assert matches(p,g)==[(1,'a'),(2,'b')]
    assert matches(p,g,.75)==[(2,'a'),(3,'b')]
    for x,y in [(p,g),(p,[]),([],g),([],[])]:
        second=verify_matches(x,y)
        for t in (.5,.75):assert matches(x,y,t)==second[t]
    assert len(matches(p,g,typed=False))==3
    c,h,l=evaluate_image(dict(panel='external',family='f',photo='f'),g,{'G':p,'K00':p,'K10':p,'K01':p,'K11':[]})
    assert len(c)==30 and sum(q['lost'] for q in changed(h) if q['unit']=='all' and q['before']=='G')==2
    assert all(q['fp'] is None and q['micro_f1_pct'] is None for q in aggregates(c)['totals'])
    assert view(c[:6],True)['fp']==2 and view(c[:6],True)['fn']==1
def test_fixture_arithmetic():
    assert percent(ratio(345*2,583+607))==57.98319
    assert percent(ratio(449*2,583+519))==81.4882
if __name__=='__main__':
    test_matching();test_fixture_arithmetic()
    print('Pass: label filtering, stable ties, thresholds, duplicates, no positives, no predictions, geometric and partial scoring')
