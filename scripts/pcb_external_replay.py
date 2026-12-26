"""Offline check against the labelled evaluation subset, without another inference run."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_transfer import CODES, gather, match, semantic


def verify(root):
    def js(name):
        return json.loads((root / name).read_text(encoding="utf-8-sig"))

    expected = js("det.lock")["hash"]
    expected.update(js("oyclass.lock")["sha"])
    for name in ("oyu_out.json", "rod_out.json", "oyclassification.json"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError("Changed prediction: " + name)
    pred = js("oyu_out.json")
    hr = js("rod_out.json")
    if len(pred) != 190 or set(hr) != {str(j)+'.jpg' for j in range(1, 54)}:
        raise ValueError("Unexpected image inventory")
    counts = {}
    with zipfile.ZipFile(root / "labels.zip") as z:
        a = {f: z.read(f.replace('/images/', '/annfiles/').replace('.png', '.txt'))
             .decode('utf8').splitlines() for f in pred}
        gt, det, _, groups = gather(a, pred)
        for f, r in hr.items():
            raw = z.read(f"PCBDataset/RGB/General/{Path(f).stem}.png")
            with Image.open(io.BytesIO(raw)) as label:
                if list(label.size) != r["size"]:
                    raise ValueError("Image-mask mismatch")
                counts[f] = semantic(np.asarray(label), r["boxes"])
    per_id = {}
    order = []
    for code in groups:
        correct = match(gt[code], det[code])
        agnostic = match(gt[code], det[code], False)
        per_id[code] = {}
        for cls in CODES.values():
            idx = [j for j, t in enumerate(gt[code]) if t["label"] == cls]
            per_id[code][cls] = [len(idx), sum(i in correct for i in idx), sum(i in agnostic for i in idx)]
        order += [t["label"] for t in gt[code]]
    labels = "capacitor resistor inductor diode transistor ic".split()
    given = {}
    for arm, guesses in js("oyclassification.json").items():
        if len(guesses) != len(order) or any(k not in range(6) for k in guesses):
            raise ValueError("Unexpected predictions on given boxes")
        given[arm] = {c: sum(labels[k] == truth == c for k, truth in zip(guesses, order))
                      for c in CODES.values()}
    pixels = {cl: {k: sum(r[cl][k] for r in counts.values())
                   for k in ("gt", "pred", "inter", "union", "any_box")}
              for cl in ("ic", "capacitor")}
    return {"per_id_gt_hit_any": per_id, "known_location_hits": given, "pixels": pixels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.bundle), indent=2))
