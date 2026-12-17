"""Replay and inspect frozen per-board predictions with explicit data paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from metrics import unpack,prf,self_test

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--annotations",type=Path)
    parser.add_argument("--predictions-sha256")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        print("Synthetic scoring checks passed.")
        return
    if any(x is None for x in (args.predictions,args.annotations,args.predictions_sha256,args.output)):
        parser.error("Pass frozen predictions, expected SHA-256, annotation path and output CSV.")
    if digest(args.predictions)!=args.predictions_sha256.lower():
        raise ValueError("Prediction SHA-256 mismatch")
    rows=[json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    gt=json.loads(args.annotations.read_text(encoding="utf-8"))["w_roi_6board"]
    rows=[row for row in rows if row["track"]=="main"]
    keys={(row["side_id"],row["model"],row["mode"]) for row in rows}
    allowed={"s1_front","s2_front","s3_front","s4_front","s20_front","s30_front"}
    if len(keys)!=len(rows) or set(gt)!=allowed or {r["side_id"] for r in rows}!=allowed:
        raise ValueError("Unexpected cohort or duplicated results")
    output=[]
    for row in rows:
        if not row["complete"]:
            continue
        sid=row["side_id"]
        labels=gt[sid]["annotations"]
        preds=row["boxes"]
        primary, at75, geometry, _, _, _=unpack(preds, labels)
        n=len(primary)
        output.append(dict(board=sid,model=row["model"],mode=row["mode"],**prf(n,len(preds)-n,len(labels)-n),tp75=len(at75),geom_max=len(geometry)))
    if not output:
        raise ValueError("No complete rows for scoring")
    with args.output.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(output[0]))
        w.writeheader()
        w.writerows(output)
if __name__=="__main__":
    main()
