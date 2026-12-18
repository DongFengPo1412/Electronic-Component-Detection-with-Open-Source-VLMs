from pathlib import Path
import csv, hashlib, json, re, os
def resource_root(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} to the corresponding local directory")
    return Path(value).resolve()

ROOT = resource_root("PCB_B2_RUN_ROOT")
PREV = resource_root("PCB_B2_CONFIG_ROOT")
ROUND71 = resource_root("PCB_B2_TRAIN_ROOT")
MODELS = {"qwen3": "Qwen3-VL-2B-Instruct", "qwen2": "Qwen2-VL-2B-Instruct", "deepseek": "DeepSeek-VL-1.3B-Chat"}
BOARDS = {"s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"}
CLASSES = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic")
DENIED = re.compile(r"(?i)(?:^|[^a-z0-9])(?:s(?:10|12|16|19|24|31)(?=$|[^0-9])|pcb_(?:48|64|21)[fb]?(?=$|[^0-9]))")
def allow(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root) or DENIED.search(str(path)):
        raise ValueError("Path outside authorized scope")
    return path
def sha(path):
    with Path(path).open("rb") as handle:
        digest_obj = hashlib.sha256()
        for block in iter(lambda: handle.read(1048576), b''):
            digest_obj.update(block)
        return digest_obj.hexdigest()
def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    pending.replace(path)
def jsonl(path, records):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in records), encoding="utf8")
def table(path, records):
    with Path(path).open("w", encoding="utf8", newline="") as handle:
        if records:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
            writer.writeheader()
            writer.writerows(records)
def stable(purpose, key):
    return digest(f"P1B2-v1|{purpose}|{key}"), key
def target(model, sample):
    if model == "qwen2":
        parts = []
        for obj in sample["targets"]:
            x1,y1,x2,y2 = map(int,obj["bbox_norm1000"])
            parts.append(f"<|object_ref_start|>{obj['label']}<|object_ref_end|><|box_start|>({x1},{y1}),({x2},{y2})<|box_end|>")
        return "".join(parts) or "[]"
    return json.dumps([{"bbox_2d": list(map(int,obj["bbox_norm1000"])), "label": obj["label"]}
                       for obj in sample["targets"]], separators=(",", ":"))
