"""Launch the frozen single-image worker with the application's CUDA preflight."""
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "scripts/phase1_rounds/round107-110"))

from pcb_vlm.inference.gpu_gate import probe_gpu_gate
from worker import run_worker


def main():
    model, workdir = sys.argv[1:]
    folder = Path(workdir)
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    gate = probe_gpu_gate(float(config["gpu_gate"].get("min_free_mib", 5500.0)), 6144.0)
    (folder / "gpu_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    if not gate["passed"]:
        raise SystemExit(f"GPU gate rejected call: {gate}")
    run_worker(model, folder / "input.json", config_path, folder)


if __name__ == "__main__":
    main()
