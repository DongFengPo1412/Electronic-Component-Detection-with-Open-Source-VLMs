"""Run in this directory using python -B -m unittest test_measures. No GPU."""
from metrics import *
from crosscheck import audit, _max_bipartite
import unittest, random
class Checks(unittest.TestCase):
    def test_grid(self):
        p={'centers':[[32,64],[33,65],[709,34]],'valid':[720,768],'border':[[28,60,54,100]]}
        ix,o,c,m=center_grid(p)
        self.assertEqual(ix,[49])
        self.assertNotIn(49,o)
        self.assertIn(48,o);self.assertIn(23,o)
        self.assertEqual((1,1),(c,m))
        p['centers'].reverse();self.assertEqual((ix,o,c,m),center_grid(p))
    def test_capacity(self):
        row=lambda x,y,c:dict(bbox=[x,0,y,4],label=c)
        g=[row(0,6,'ic'),row(3,9,'ic')]
        p=[row(1.5,7.5,'ic'),row(0,6,'diode')]
        a=assignment(g,p)
        self.assertEqual(a,dict(pairs50=[[0,0]],pairs75=[],capacity=2))
        self.assertEqual(a,audit({'p':g},{'p':p},{'p':'family'})['boards']['p'])
        p=[row(0,3,'ic')]*2
        self.assertEqual(assignment(g,p)['pairs50'],[[0,0]])
        p=[row(0,4.5,'ic')]
        self.assertEqual(assignment(g,p)['pairs75'],[[0,0]])
        self.assertEqual(assignment(g,[])['capacity'],0)
    def test_graphs(self):
        # Exhaustive non-greedy assignment cases for the alternate implementation.
        for code in range(512):
            mask=[[j for j in range(3) if code & (1<<(3*i+j))]for i in range(3)]
            expected=max(sum(j in mask[i]for i,j in enumerate(p)) for p in itertools.permutations(range(3)))
            self.assertEqual(_max_bipartite(mask,3),expected)
    def test_counters(self):
        rng=random.Random(37);fams={str(i):str(max(i-2,0)) for i in range(6)}
        def rows():
            def new():
                x,y=rng.randrange(15),rng.randrange(15)
                return dict(label=rng.choice(K),bbox=[x,y,x+10,y+10])
            return {k:[new()for _ in range(rng.randrange(9))] for k in fams}
        for _ in range(32):
            g,p,q=rows(),rows(),rows()
            a,ra=per_board(g,p,fams);b,rb=per_board(g,q,fams)
            other=audit(g,p,fams)
            self.assertEqual(other['boards'],a)
            va=verdict(ra,rb,sum(z['capacity'] for z in a.values()),sum(z['capacity'] for z in b.values()))
            for k,v in other['summary'].items():self.assertAlmostEqual(v,va['A'][k])
            for k in other['omit']:self.assertAlmostEqual(va['omit'][k]['a'],other['omit'][k])
            self.assertFalse(verdict(ra,ra,1,1)['advance'])
    def test_alarm(self):
        r=training_flags([F(i,20)for i in range(5)],[F(i,100)for i in (20,22,20,20,21)])
        self.assertEqual(r['consecutive_overfit_mark_indices'],[3])
        self.assertFalse(r['endpoint_drop'])
if __name__=='__main__':unittest.main()
