"""Build an offline Phase 2 launch from verified runtime, protocol and question files."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "protocol", "questions", "output", "workspace"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    runtime = read(args.runtime)
    protocol = read(args.protocol)
    questions = read(args.questions)
    expected = {
        "qwen2": "Qwen2-VL-2B-Instruct",
        "qwen3": "Qwen3-VL-2B-Instruct",
        "deepseek": "DeepSeek-VL-1.3B-Chat",
    }
    if not isinstance(questions, list) or len(questions) != 10 or {q["id"] for q in questions} != {
        f"{index:02d}" for index in range(1, 11)
    }:
        parser.error("An authorized frozen set of ten questions is required")
    for key, name in expected.items():
        model = protocol.get("models", {}).get(name, {})
        configured = runtime.get("models", {}).get(key, {})
        snapshot = Path(model.get("snapshot_dir") or ".").resolve()
        if not model.get("prompt") or not configured.get("local_dir") or not snapshot.is_dir():
            parser.error(f"Missing frozen prompt or snapshot for {name}")
        if snapshot != Path(configured["local_dir"]).resolve():
            parser.error(f"Runtime and frozen snapshot disagree for {name}")
        if model.get("overlay") and not Path(model["overlay"]).resolve().is_dir():
            parser.error(f"Missing offline dependency overlay for {name}")
    detector = runtime.get("models", {}).get("yolo11n_fics_r15", {})
    if not detector.get("weights") or not Path(detector["weights"]).is_file():
        parser.error("Missing local R15 weights")
    if args.workspace.exists() and any(args.workspace.iterdir()):
        parser.error("Use a new empty workspace for the candidate")
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.output.resolve() / file for file in ("runtime.json", "launch.json")]
    if any(path.exists() for path in paths):
        parser.error("An output configuration already exists")
    runtime.update(phase2_vlm_protocol=str(args.protocol.resolve()),
                   phase2_vlm_questions=str(args.questions.resolve()))
    write(paths[0], runtime)
    write(paths[1], dict(workspace_root=str(args.workspace.resolve()), runtime_config=str(paths[0]),
                         host="127.0.0.1", port=8834, allow_port_fallback=False))
    print(paths[1])


if __name__ == "__main__":
    main()
