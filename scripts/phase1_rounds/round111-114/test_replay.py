import copy
import itertools
import unittest
from verify_replay import check_matrix,validate_boxes,LEGACY,LOCAL,BOARDS,MODELS
from gates import decision,overfit,stalled

def legacy_fixture():
    matrix=[]
    req=[]
    for b,m in itertools.product(BOARDS,MODELS):
        for mode, n in (("W",1),("T",BOARDS[b])):
            matrix.append(dict(model=m,side_id=b,mode=mode,boxes=[],complete=True,logical_seen=n,logical_expected=n))
            ids=[f"{b}__W"] if mode=="W" else [f"{b}__T_{i:03d}" for i in range(n)]
            req.extend(dict(call_id=ident,model=m,track="main") for ident in ids)
    return matrix,{b:{"annotations":[]} for b in BOARDS},req

class ReplayTest(unittest.TestCase):
    def test_exact_legacy_matrix(self):
        rows,gt,req=legacy_fixture()
        check_matrix(rows,gt,LEGACY,requests=req)
        for broken in (rows[:-1],rows+rows[:1]):
            with self.assertRaises(ValueError): check_matrix(broken,gt,LEGACY,requests=req)
        with self.assertRaises(ValueError):check_matrix(rows,gt,LEGACY,requests=req[:-1])
        rows[0]["logical_seen"]=0
        with self.assertRaises(ValueError):check_matrix(rows,gt,LEGACY,requests=req)

    def test_local_positions(self):
        scope={b:[f"{b}__T_{i:03d}" for i in range(8)] for b in BOARDS}
        rows=[dict(model="qwen3",side_id=b,protocol=LOCAL,mode=arm,boxes=[],complete=True,
                   logical_expected=8,logical_seen=8,call_ids=list(ids))
              for b,ids in scope.items() for arm in ("A0","step24")]
        gt={b:{"annotations":[]} for b in scope}
        m={"models":["qwen3"],"boards":scope,"protocol":LOCAL}
        check_matrix(rows,gt,LOCAL,manifest=m)
        changed=copy.deepcopy(rows)
        changed[0]["call_ids"][-1]="fabricated"
        with self.assertRaises(ValueError):check_matrix(changed,gt,LOCAL,manifest=m)
        changed=copy.deepcopy(rows)
        changed[0]["protocol"]="different"
        with self.assertRaises(ValueError):check_matrix(changed,gt,LOCAL,manifest=m)

    def test_boxes(self):
        validate_boxes([dict(label="capacitor",bbox=[0,0,1,1])])
        for coords in ([0,0,float("inf"),1],[1,1,1,1],[1,0,0,1],[0,0,"1",1]):
            with self.assertRaises(ValueError):validate_boxes([dict(label="resistor",bbox=coords)])
        with self.assertRaises(ValueError):validate_boxes([dict(label="unknown",bbox=[0,0,1,1])])

    def test_decision_limits(self):
        self.assertTrue(all(decision(.01,-.01,4,[0]*6,[],None,True).values()))
        self.assertFalse(all(decision(.01,-.01,1,[0]*6,[],None,True).values()))
        self.assertFalse(all(decision(.01,None,4,[0]*6,[],None,True).values()))
        self.assertFalse(all(decision(.01,-.01,4,[-.0001]*6,[],None,True).values()))
        self.assertEqual(overfit([(0,.10,.20),(6,.12,.17),(12,.14,.17)]),12)
        self.assertEqual(stalled([(0,.10,.20),(6,.12,.201),(12,.14,.202)]),12)

if __name__=="__main__":unittest.main()
