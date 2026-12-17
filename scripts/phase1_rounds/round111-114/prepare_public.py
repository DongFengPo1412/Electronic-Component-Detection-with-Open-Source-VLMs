"""Create the R109 input-only manifest from explicitly supplied FICS DSLR originals."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round107-110"))
from dslr_tiling_r69 import compute_board_roi, generate_padded_tiles_768, render_tile_image
from guard_r68 import assert_not_sealed_path
from PIL import Image

COHORT=("s20","s4","s2","s3","s1","s30")
COUNTS=(35,66,88,96,104,117)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

def materialize(board, source, output):
    info=compute_board_roi(source)
    specs,_=generate_padded_tiles_768(info["roi_box"])
    side=board+"_front"
    whole=output/f"{side}_whole.png"
    with Image.open(source) as raw:
        image=raw.convert("RGB")
    image.crop(info["roi_box"]).save(whole)
    tiles=[]
    for spec in specs:
        tile=output/f"{side}_tile_{spec.tile_index:03d}.png"
        render_tile_image(image,spec).save(tile)
        tiles.append(dict(asdict(spec),image_path=tile.name,image_sha256=sha(tile)))
    return dict(info,board_id=board,side_id=side,family_id=f"FICS_UNIQ_{board.upper()}",
                whole_roi_png=whole.name,whole_roi_sha256=sha(whole),tiles=tiles,original_sha256=sha(source))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--sources",type=Path,required=True,help="Map each board ID to relative original path and expected SHA-256")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    root=args.data_root.resolve()
    inputs=json.loads(args.sources.read_text(encoding="utf8"))
    if set(inputs)!=set(COHORT):
        p.error("Only the six R109 boards may be supplied")
    paths={}
    for board in COHORT:
        desc=inputs[board]
        path=(root/desc["path"]).resolve()
        assert_not_sealed_path(path)
        if not path.is_relative_to(root) or Path(desc["path"]).is_absolute() or path.stem!=board+"_front":
            raise ValueError("Source is outside the board-specific allowlist")
        if sha(path)!=desc["sha256"].lower():
            raise ValueError("Source SHA-256 mismatch")
        paths[board]=path
    args.output.mkdir(parents=True)
    boards=[materialize(b,paths[b],args.output) for b in COHORT]
    if [len(b["tiles"]) for b in boards]!=list(COUNTS):
        raise ValueError("Retiled dimensions differ from R109")
    (args.output/"inputs_only.json").write_text(json.dumps(dict(gt_included=False,boards=boards),indent=2),encoding="utf8")
if __name__=="__main__":main()
