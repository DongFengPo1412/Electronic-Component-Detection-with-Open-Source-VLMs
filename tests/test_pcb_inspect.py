from pathlib import Path
import base64
import hashlib
import csv
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_inspect import inspect_board, load_model


class FakeModel:
    def predict(self, **kwargs):
        images = kwargs["source"]
        assert len(images) == 1 and kwargs["device"] == "cpu"
        assert tuple(images[0][0, 0]) == (3, 2, 1)
        data = np.array([[20, 10, 50, 40, .25, 1], [40, 10, 80, 55, .2499, 0],
                         [200, 180, 300, 350, .99, 0]], dtype=float)
        return [SimpleNamespace(boxes=SimpleNamespace(data=data))]


class TestDetector(unittest.TestCase):
    def test_reject_other_weights_without_loading(self):
        with self.assertRaises(ValueError):
            load_model(Path(__file__), None)

    def test_small_roi_and_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            img, folder = Path(d)/"tiny.png", Path(d)/"result"
            Image.new("RGB", (120, 90), (1, 2, 3)).save(img)
            result = inspect_board(FakeModel(), img, folder)
            self.assertEqual(result["counts"]["resistor"], 1)
            self.assertEqual(len(result["boxes"]), 1)
            self.assertEqual(result["boxes"][0]["bbox"], [20, 10, 50, 40])
            self.assertEqual(json.loads((folder/"detections.json").read_bytes()), result)
            with (folder/"boxes.csv").open(encoding="utf-8-sig") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)
            html = (folder/"index.html").read_text(encoding="utf-8")
            self.assertNotIn("__BUNDLE__", html)
            bundle = json.loads(html.split("const pack=")[1].split(";", 1)[0])
            self.assertEqual(set(bundle), {"board.jpg", "raw.json", "boxes.csv", "detections.json"})
            for name, (hexdigest, encoded) in bundle.items():
                raw = (folder/name).read_bytes()
                self.assertEqual(base64.b64decode(encoded), raw)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), hexdigest)
            self.assertNotIn('im.src="board.jpg"', html)
            with self.assertRaises(FileExistsError):
                inspect_board(FakeModel(), img, folder)


if __name__ == "__main__":
    unittest.main()
