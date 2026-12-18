"""Boundary checks on the archived wave-two loss and CPU replay contracts."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from replay import matrix, load_locked, read_json, open_rows, file_sha
from rules import coefficients, first_step_ok, mechanism, remaining_budget, response_kind

FIXTURE=Path(__file__).resolve().parent/"synthetic"

class WaveTwoTests(unittest.TestCase):
    def setUp(self):
        self.data=FIXTURE
        self.files={"predictions":self.data/"predictions.jsonl","gt":self.data/"annotations.json",
                    "requests":self.data/"requests.csv","config":self.data/"identity.json"}
        self.gt=read_json(self.files["gt"])
        self.conf=read_json(self.files["config"])
        self.requests=open_rows(self.files["requests"])
        self.rows=[json.loads(s) for s in self.files["predictions"].read_text().splitlines()]

    def test_exact_synthetic_schedule(self):
        self.assertEqual(len(matrix(self.rows,self.gt,self.requests,self.conf,"synthetic")),3)
        for rows in (self.rows[:-1],self.rows+self.rows[-1:]):
            with self.assertRaises(ValueError):
                matrix(rows,self.gt,self.requests,self.conf,"synthetic")
        changed=copy.deepcopy(self.rows)
        changed[-1]["call_ids"].append(changed[-1]["call_ids"][0])
        with self.assertRaises(ValueError):
            matrix(changed,self.gt,self.requests,self.conf,"synthetic")

    def test_digest_and_status(self):
        load_locked(FIXTURE/"lock.json",self.files,"synthetic")
        with self.assertRaises(ValueError):
            load_locked(FIXTURE/"identity.json",self.files,"synthetic")
        with self.assertRaises(ValueError):
            load_locked(FIXTURE/"lock.json",dict(self.files,gt=FIXTURE/"identity.json"),"synthetic")
        changed=copy.deepcopy(self.requests)
        changed[0]["status"]="unknown"
        with self.assertRaises(ValueError):
            matrix(self.rows,self.gt,changed,self.conf,"synthetic")
        with self.assertRaises(ValueError):
            matrix(self.rows,self.gt,self.requests[:-1],self.conf,"synthetic")

    def test_category_and_coordinates(self):
        changed=copy.deepcopy(self.rows)
        changed[-1]["boxes"][0]["label"]="unknown"
        with self.assertRaises(ValueError):
            matrix(changed,self.gt,self.requests,self.conf,"synthetic")
        changed[-1]["boxes"][0].update(label="ic",bbox=[0,1,0,4])
        with self.assertRaises(ValueError):
            matrix(changed,self.gt,self.requests,self.conf,"synthetic")

    def test_microbatch_weights(self):
        positive={"targets":[{}]}
        empty={"targets":[]}
        self.assertEqual(coefficients("qwen2",[positive]*7+[empty]),[8/57]*7+[1/57])
        self.assertEqual(coefficients("deepseek",[empty]*8),[.125]*8)
        self.assertEqual(coefficients("qwen3",[positive]*7+[empty]),[.125]*8)
        with self.assertRaises(ValueError):
            coefficients("qwen2",[positive]*7)

    def test_first_step_and_mechanism(self):
        row=dict(images=["ids"],loss=1.0,grad_norm=2.0)
        meta=dict(init_sha="base",frozen_sha="state",module_names=["projection"],trainable_params=12)
        state=dict(adapter_sha="adapter")
        drift=dict(adapter_sha="changed")
        self.assertTrue(first_step_ok("qwen2",row,row,meta,meta,state,state))
        self.assertFalse(first_step_ok("qwen2",row,row,meta,meta,state,drift))
        self.assertTrue(first_step_ok("qwen3",row,row,meta,meta,state,drift))
        self.assertTrue(all(mechanism("qwen3",19,54,None,0,0,False).values()))
        self.assertFalse(all(mechanism("qwen3",18,54,None,0,0,False).values()))
        self.assertFalse(all(mechanism("deepseek",0,2,None,24,2,False).values()))

    def test_status_and_cost(self):
        row=dict(raw_text="[]<|im_end|>",eos_hit=True,truncated_512=False,parsed_items=[],
                 dropped_invalid=0,parse_status="explicit_empty")
        self.assertEqual(response_kind(row),"explicit_empty")
        self.assertEqual(response_kind(dict(row,raw_text="[[]]")),"no_parse")
        hit=dict(label="resistor",norm_box=[10,20,40,50])
        self.assertEqual(response_kind(dict(row,parsed_items=[hit],eos_hit=False,truncated_512=True)),"truncated")
        self.assertEqual(response_kind(dict(row,parsed_items=[hit],raw_text="objects",parse_status="ok")),"complete_nonempty")
        self.assertEqual(remaining_budget("qwen2",{"qwen2":1200},[
            dict(model="qwen2",wall_s=0.5),dict(model="deepseek",wall_s=305),
            dict(model="qwen2",wall_s=14399.5)]),0)

if __name__=="__main__":
    unittest.main()
