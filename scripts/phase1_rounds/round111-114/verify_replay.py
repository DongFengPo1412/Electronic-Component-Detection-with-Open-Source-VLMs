"""Validate result scope and compute metrics from a frozen prediction export."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

LEGACY = "r109-w512-t768-512"
LOCAL = "b2-core-windows-v1"
SYNTHETIC = "synthetic-v1"
BOARDS = {"s1_front":104, "s2_front":88, "s3_front":96, "s4_front":66, "s20_front":35, "s30_front":117}
MODELS = ("qwen3", "qwen2", "deepseek")
LABELS = {"capacitor","resistor","inductor","diode","transistor","ic"}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

def validate_boxes(items):
    for item in items:
        coords=item.get("bbox",item.get("bbox_xyxy"))
        if (item.get("label") not in LABELS or not isinstance(coords,list) or len(coords)!=4
                or not all(type(v) in (int,float) and math.isfinite(v) for v in coords)
                or not (coords[0]<coords[2] and coords[1]<coords[3])
                or not math.isfinite(item.get("score",1.0))):
            raise ValueError("Invalid prediction or annotation")

def check_matrix(rows, gt, protocol, manifest=None, requests=None):
    if protocol==LEGACY:
        if set(gt)!=set(BOARDS): raise ValueError("Unexpected GT scope")
        expected={(m,b,mode):1 if mode=="W" else BOARDS[b] for m,b,mode in itertools.product(MODELS,BOARDS,("W","T"))}
        counts={(m,f"{b}__W") for m,b in itertools.product(MODELS,BOARDS)}
        counts|={(m,f"{b}__T_{i:03d}") for m,b in itertools.product(MODELS,BOARDS) for i in range(BOARDS[b])}
        request_keys=[(r["model"],r["call_id"]) for r in requests if r["track"]=="main"]
        if set(request_keys)!=counts or len(request_keys)!=len(counts):
            raise ValueError("Legacy request inventory mismatch")
    elif protocol in (LOCAL,SYNTHETIC):
        if manifest.get("protocol")!=protocol:raise ValueError("Wrong local manifest protocol")
        boards=manifest["boards"]
        if set(boards)!=set(gt):raise ValueError("Wrong local annotation boards")
        if protocol==LOCAL and (set(boards)!=set(BOARDS)):
            raise ValueError("Wrong B2 board coverage")
        for board, ids in boards.items():
            if not ids or len(ids)!=len(set(ids)): raise ValueError("Duplicate or empty window inventory")
            if protocol==LOCAL and (len(ids)!=8 or not set(ids)<={f"{board}__T_{i:03d}" for i in range(BOARDS[board])}):
                raise ValueError("B2 must identify eight actual T positions per board")
        models=manifest["models"]
        if not models or len(models)!=len(set(models)) or not set(models)<=set(MODELS):
            raise ValueError("Unknown or duplicate models")
        expected={(m,b,arm):len(boards[b]) for m,b,arm in itertools.product(models,boards,("A0","step24"))}
        for row in rows:
            if sorted(row["call_ids"])!=sorted(boards[row["side_id"]]):
                raise ValueError("Unexpected B2 positions")
    else: raise ValueError("Unknown protocol")
    seen=set()
    for row in rows:
        if row.get("protocol",LEGACY)!=protocol:raise ValueError("Prediction protocol mismatch")
        key=(row["model"],row["side_id"],row["mode"])
        if key in seen or key not in expected:
            raise ValueError("Duplicated or unexpected comparison")
        if not row["complete"] or row["logical_seen"]!=expected[key] or row["logical_expected"]!=expected[key]:
            raise ValueError("Incomplete comparison")
        validate_boxes(row["boxes"])
        seen.add(key)
    if seen!=set(expected):raise ValueError("Incomplete comparison matrix")
    for board in gt.values():validate_boxes(board["annotations"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,required=True)
    parser.add_argument("--predictions-sha256",required=True)
    parser.add_argument("--annotations",type=Path,required=True)
    parser.add_argument("--annotations-sha256",required=True)
    parser.add_argument("--requests",type=Path,help="R109 request_status.csv")
    parser.add_argument("--requests-sha256")
    parser.add_argument("--manifest",type=Path,help="Frozen local window inventory")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--protocol",choices=(LEGACY,LOCAL,SYNTHETIC),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    for path,expected in [(args.predictions,args.predictions_sha256),(args.annotations,args.annotations_sha256),
                          (args.requests,args.requests_sha256),(args.manifest,args.manifest_sha256)]:
        if path is not None and (not expected or digest(path)!=expected.lower()):
            raise ValueError("Input SHA-256 mismatch")
    if args.protocol==LEGACY and args.annotations_sha256.lower()!="438a1e6b33cab2f06af7fc5b998fb64e531f0cf13e52a34cc19e0d805babcfa5":
        raise ValueError("Unexpected R109 annotation SHA-256")
    predictions=[json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    annotations=json.loads(args.annotations.read_text(encoding="utf-8"))
    manifest=requests=None
    if args.protocol==LEGACY:
        annotations=annotations["w_roi_6board"]
        if args.requests is None:parser.error("--requests is required for the R109 protocol")
        with args.requests.open(encoding="utf-8",newline="") as f: requests=list(csv.DictReader(f))
        if any(r["status"] in ("unavailable_after_attempt","not_executed") for r in requests if r["track"]=="main"):
            raise ValueError("Unfinished historical request")
        predictions=[row for row in predictions if row["track"]=="main"]
    else:
        if args.manifest is None:parser.error("--manifest is required for local window replay")
        manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    check_matrix(predictions, annotations, args.protocol, manifest, requests)
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round107-110"))
    from metrics import unpack, prf
    records=[]
    for row in predictions:
        gt=annotations[row["side_id"]]["annotations"]
        a,b,g,*_=unpack(row["boxes"],gt)
        records.append(dict(board=row["side_id"],model=row["model"],mode=row["mode"],
            **prf(len(a),len(row["boxes"])-len(a),len(gt)-len(a)),tp75=len(b),geometry=len(g),
            tp_ids="|".join(str(gt[i].get("ann_id",i)) for i in sorted(a))))
    with args.output.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,list(records[0]))
        writer.writeheader()
        writer.writerows(records)

if __name__=="__main__":main()
