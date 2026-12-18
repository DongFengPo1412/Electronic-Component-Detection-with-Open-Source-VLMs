"""CPU replay for the precisely identified wave-two matrix or a small synthetic fixture."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

MODELS = {"qwen3", "qwen2", "deepseek"}
ARMS = {"A0", "B2-1", "B2-2"}
BOARD_GT = dict(s1_front=21, s2_front=9, s3_front=21, s4_front=27, s20_front=36, s30_front=48)
CLASSES = {"capacitor", "resistor", "inductor", "diode", "transistor", "ic"}
REPLAY_ROOT = Path(__file__).resolve().parent

def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def load_locked(lock_path, files, mode):
    trusted = read_json(REPLAY_ROOT/"trusted_sha256.json")
    if file_sha(lock_path) != trusted[mode]:
        raise ValueError("Replay lock does not identify the archived data")
    lock = read_json(lock_path)
    for key, path in files.items():
        if file_sha(path) != lock["files"][key]:
            raise ValueError(f"Unexpected {key} digest")
    return lock

def open_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def validate_boxes(objects):
    for item in objects:
        box = item["bbox"]
        if item["label"] not in CLASSES or not isinstance(box,list) or len(box)!=4:
            raise ValueError("Invalid category or box")
        if not all(type(v) in (int,float) and math.isfinite(v) for v in (*box,item.get("score",1.0))):
            raise ValueError("Invalid coordinate or score")
        if not (box[0]<box[2] and box[1]<box[3]):
            raise ValueError("Degenerate box")

def matrix(predictions, gt, requests, config, mode):
    identity = config["protocol"]
    if identity != ("synthetic-wave2" if mode=="synthetic" else "b2-wave2-r115-118"):
        raise ValueError("Invalid protocol")
    if set(config["arms"]) != ARMS:
        raise ValueError("Comparison arms are incomplete")
    models = config["models"]
    boards = config["boards"]
    if mode!="synthetic":
        if set(models)!=MODELS or set(boards)!=set(BOARD_GT) or any(len(c)!=8 for c in boards.values()):
            raise ValueError("Incomplete formal identity")
        if {side:len(items) for side,items in gt.items()} != BOARD_GT:
            raise ValueError("Unexpected annotation scope")
    if len(set(models))!=len(models) or set(boards)!=set(gt):
        raise ValueError("Duplicate model or incompatible annotations")
    for side, ts in boards.items():
        if not ts or len(set(ts))!=len(ts):
            raise ValueError("Duplicate or absent location")
        validate_boxes(gt[side])
        if len({x["ann_id"] for x in gt[side]})!=len(gt[side]):
            raise ValueError("Duplicate annotation IDs")
    expected={(model,arm,side):set(ts) for model in models for arm in ARMS for side,ts in boards.items()}
    schedule={(m,a,side,c) for (m,a,side),cs in expected.items() for c in cs}
    request_index={}
    for r in requests:
        k=(r["model"],r["arm"],r["side"],r["call_id"])
        if k not in schedule or k in request_index or r["status"] not in ("received","not_run_or_incomplete"):
            raise ValueError("Unexpected, duplicated or unknown request")
        request_index[k]=r["status"]
    if set(request_index)!=schedule:
        raise ValueError("Missing request status")
    recorded=set()
    for r in predictions:
        k=(r["model"],r["arm"],r["side"])
        if k not in expected or k in recorded or r["complete"] is not True:
            raise ValueError("Invalid result group")
        if expected[k]!=set(r["call_ids"]) or len(expected[k])!=len(r["call_ids"]):
            raise ValueError("Wrong location set")
        if any(request_index[(*k,c)]!="received" for c in expected[k]):
            raise ValueError("Incomplete group claims completion")
        validate_boxes(r["boxes"])
        recorded.add(k)
    if mode!="partial" and (recorded!=set(expected) or set(request_index.values())!={"received"}):
        raise ValueError("Formal replays require every requested result")
    if mode=="partial" and any(all(request_index[(*k,c)]=="received" for c in expected[k]) for k in expected.keys()-recorded):
        raise ValueError("Partial export omitted a complete group")
    return recorded

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("formal","partial","synthetic"),required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True,help="Directory with the four file names in REPRODUCTION.md")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    paths={key:args.data/name for key,name in {"predictions":"predictions.jsonl","gt":"annotations.json",
                                              "requests":"requests.csv","config":"identity.json"}.items()}
    load_locked(args.lock,paths,args.mode if args.mode=="synthetic" else "archived")
    gt=read_json(paths["gt"])
    pred=[json.loads(line) for line in paths["predictions"].read_text(encoding="utf8").splitlines()]
    matrix(pred,gt,open_rows(paths["requests"]),read_json(paths["config"]),args.mode)
    sys.path.insert(0,str(REPLAY_ROOT.parent/"round107-110"))
    from metrics import unpack, prf
    with args.output.open("x",encoding="utf8",newline="") as handle:
        writer=csv.DictWriter(handle,["model","arm","side","tp","fp","fn","gt","pred","precision",
                                      "recall","f1","tp75","geometry","tp_ids"])
        writer.writeheader()
        for r in pred:
            g=gt[r["side"]]
            hits,hit75,geom,*_=unpack(r["boxes"],g)
            stat=prf(len(hits),len(r["boxes"])-len(hits),len(g)-len(hits))
            writer.writerow(dict(model=r["model"],arm=r["arm"],side=r["side"],**stat,
                                 tp75=len(hit75),geometry=len(geom),
                                 tp_ids="|".join(str(g[i]["ann_id"]) for i in sorted(hits))))

if __name__=="__main__":
    main()
