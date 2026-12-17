"""Run an input-only PCB manifest with local weights and isolated model processes."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--weights-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--budget-seconds",type=int,default=57600)
    parser.add_argument("--python",type=Path,default=Path(sys.executable))
    args=parser.parse_args()
    import time
    from hashlib import sha256
    from guard_r68 import assert_not_sealed_path
    from dslr_tiling_r69 import TileSpec, inverse_map_box_from_whole, reconstruct_board_from_tile_preds, same_class_nms
    def within(root, name):
        candidate=(root/str(name)).resolve()
        if not candidate.is_relative_to(root.resolve()):
            raise ValueError("Explicit path leaves authorized root")
        return str(candidate)
    base=json.loads(args.inputs.read_text(encoding="utf-8"))
    if base.get("gt_included") is not False or not isinstance(base.get("boards"),list):
        raise ValueError("Input must use the frozen inputs-only manifest schema")
    config=json.loads(args.config.read_text(encoding="utf-8"))
    for value in config["models"].values():
        for key in ("snapshot_dir","overlay"):
            if value.get(key):
                value[key]=within(args.weights_root,value[key])
    args.output.mkdir(exist_ok=False,parents=True)
    config_path=(args.output/"model_config.json").resolve()
    config_path.write_text(json.dumps(config,ensure_ascii=False),encoding="utf-8")
    began=time.monotonic()
    expected_tiles=(35,66,88,96,104,117)
    progress_path=args.output/"run_status.json"
    completed=[]
    def progress(status,reason=""):
        progress_path.write_text(json.dumps(dict(protocol="r109-w512-t768-512",
              status=status, reason=reason, completed_groups=completed,expected_groups=18),indent=2),
              encoding="utf-8")
    progress("partial","running")
    if tuple(len(b["tiles"]) for b in base["boards"])!=expected_tiles:
        progress("partial","tile count mismatch")
        raise ValueError("R109 requires its original per-board tile positions")
    def digest(path):
        h=sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda:f.read(1048576),b""):
                h.update(block)
        return h.hexdigest()
    canonical=("s20_front","s4_front","s2_front","s3_front","s1_front","s30_front")
    if tuple(b["side_id"] for b in base["boards"])!=canonical:
        raise ValueError("Board order or research scope differs from R109")
    meta_keys=("board_id","side_id","family_id","whole_roi_sha256","roi_w","roi_h")
    tile_keys=("tile_index","valid_w","valid_h","image_sha256")
    for board in base["boards"]:
        rec={k:board[k] for k in meta_keys}
        if board["side_id"]!=board["board_id"]+"_front":
            raise ValueError("Inconsistent input identity")
        rec["whole_roi_png"]=within(args.data_root,board["whole_roi_png"])
        assert_not_sealed_path(rec["whole_roi_png"])
        rec["tiles"]=[]
        for t in board["tiles"]:
            p={k:t[k] for k in tile_keys}
            p["image_path"]=within(args.data_root,t["image_path"])
            assert_not_sealed_path(p["image_path"])
            rec["tiles"].append(p)
        if [v["tile_index"] for v in rec["tiles"]]!=list(range(len(rec["tiles"]))):
            raise ValueError("Tile positions must be unique and ordered")
        calls=[rec["side_id"]+"__W"]+[f'{rec["side_id"]}__T_{v["tile_index"]:03d}' for v in rec["tiles"]]
        for model in ("qwen3","qwen2","deepseek"):
            left=args.budget_seconds-(time.monotonic()-began)
            if left<30:
                progress("partial","budget expired")
                raise SystemExit(2)
            group=(args.output/rec["side_id"]/model).resolve()
            group.mkdir(parents=True)
            plan=group/"plan.json"
            plan.write_text(json.dumps(dict(gt_included=False,boards=[rec],call_ids=calls,attempt=1)),encoding="utf-8")
            cmd=[str(args.python),"-B","-u",str(Path(__file__).with_name("worker.py").resolve()),model,str(plan),str(config_path),str(group)]
            with (group/"worker.log").open("wb") as log:
                try:
                    subprocess.run(cmd,check=True,timeout=left,stdout=log,stderr=subprocess.STDOUT,
                                   env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
                except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
                    progress("partial","worker stopped or failed")
                    raise
            raw=group/f"smoke_{model}_calls.jsonl"
            records=[json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines()]
            if len(records)!=len(calls) or set(calls)!={x["call_id"] for x in records}:
                progress("partial","worker did not produce its full request inventory")
                raise ValueError("Incomplete worker group")
            req_path=args.output/"request_status.csv"
            first=not req_path.exists()
            with req_path.open("a",encoding="utf-8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=("model","side_id","mode","track","call_id","status","image_sha256","raw_text_sha256"))
                if first: writer.writeheader()
                for row in records:
                    writer.writerow(dict(model=model,side_id=rec["side_id"],mode=row["mode"],track="main",
                                 call_id=row["call_id"],status=row["parse_status"],
                                 image_sha256=row["image_sha256"],raw_text_sha256=row["raw_text_sha256"]))
            spec=[TileSpec(**{k:t[k] for k in TileSpec.__dataclass_fields__}) for t in board["tiles"]]
            tiled=reconstruct_board_from_tile_preds(spec,{x["tile_index"]:x["parsed_items"] for x in records if x["mode"]=="T"})
            whole=[]
            for i,row in enumerate(next(x["parsed_items"] for x in records if x["mode"]=="W")):
                mapped=inverse_map_box_from_whole(row["norm_box"],board["roi_box"])
                if mapped:
                    whole.append(dict(label=row["label"],bbox=mapped,score=row.get("score",1),item_index=i))
            with (args.output/"predictions.jsonl").open("a",encoding="utf-8") as f:
                for mode,boxes in (("W",same_class_nms(whole)),("T",tiled["post_nms_boxes"])):
                    n=1 if mode=="W" else len(rec["tiles"])
                    f.write(json.dumps(dict(model=model,side_id=board["side_id"],mode=mode,track="main",complete=True,
                                           logical_expected=n,logical_seen=n,boxes=boxes))+"\n")
            completed.append({"side_id":rec["side_id"],"model":model,"requests":len(records),"raw_sha256":digest(raw)})
            progress("partial","running")
    if len(completed)!=18 or sum(r["requests"] for r in completed)!=1536:
        progress("partial","matrix incomplete")
        raise SystemExit(2)
    outputs={name:digest(args.output/name) for name in ("request_status.csv","predictions.jsonl","model_config.json")}
    (args.output/"pre_gt_manifest.json").write_text(json.dumps(outputs,indent=2),encoding="utf-8")
    progress("complete")

if __name__=="__main__":
    main()
