"""Tests on artificial geometry and vectors, no PCB photo or model needed."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_transfer import owner, in_core, match, gather, semantic, iou
from pcb_rotation import rotation_scores
from pcb_support import independent_votes


from PIL import Image, ImageOps
from pcb_crop_guard import identity, check_source


class TestTransfer(unittest.TestCase):
    def test_padded_match(self):
        ref = Image.new("RGB", (23, 11), "green")
        img = ImageOps.expand(ref, border=2, fill="white")
        item = [("dev", 4, identity(ref))]
        self.assertEqual(list(check_source(item, [("a", img)])), [("a", 2, "dev", 4)])
        img.putpixel((5, 5), (255, 231, 255))
        self.assertFalse(list(check_source(item, [("a", img)])))

    def test_overlap_and_missing_tiles(self):
        pts = [(0, 0), (824, 0), (0, 824)]
        self.assertEqual(owner((924, 924), pts), (824, 0))
        self.assertEqual(owner((923, 923), pts), (0, 0))
        with self.assertRaises(ValueError):
            owner((1200, 1200), pts)
        self.assertFalse(in_core([920, 10, 928, 15], (0, 0), pts))
        self.assertTrue(in_core([96, 10, 104, 15], (824, 0), pts))

    def test_one_copy(self):
        a, b = "00001__1024__0___0.png", "00001__1024__824___0.png"
        annotations = {a: ["920 10 928 10 928 15 920 15 D 0"],
                       b: ["96 10 104 10 104 15 96 15 D 0", "1 1 9 1 9 9 1 9 C 2",
                           "0 1 9 1 9 9 0 9 R 0", "2 1 9 1 9 9 2 9 IC-SOT23 0"]}
        preds = {a: {"boxes": []}, b: {"boxes": [
            {"label": "diode", "bbox": [96, 10, 104, 15], "score": .7}]}}
        g, d, _, _ = gather(annotations, preds)
        self.assertEqual(len(g["00001"]), 1)
        self.assertEqual(match(g["00001"], d["00001"]), {0: (0, 1.)})
        with self.assertRaises(ValueError):
            gather(annotations, {a: preds[a]})

    def test_boundary_iou_and_class(self):
        g = [{"box": [0, 0, 2, 2], "label": "a"}]
        d = [{"box": [0, 0, 4, 2], "label": "b", "score": .7}]
        self.assertEqual(iou(g[0]["box"], d[0]["box"]), .5)
        self.assertEqual(match(g, d), {})
        self.assertEqual(match(g, d * 2, False), {0: (0, .5)})

    def test_pixel_union(self):
        box = {"bbox": [-.2, 0, 1.01, 1.], "label": "ic"}
        masks = semantic(np.array([[1, 2], [3, 1]]), [box, box])
        self.assertEqual(masks["ic"], dict(gt=2, pred=2, inter=1, union=3, any_box=1))
        self.assertEqual(masks["capacitor"]["any_box"], 1)
        with self.assertRaises(ValueError):
            semantic(np.array([[255]]), [box])

    def test_vote_disagreement_and_protection(self):
        a, b = ["d", "d", "r"], [None, "r", "r"]
        self.assertEqual(independent_votes(["r", "r", "d"], [a]*3 + [b]*3, {"d"}), ["d", "r", "d"])

    def test_sample_weight_invariant(self):
        rng = np.random.default_rng(6)
        x, q = rng.normal(size=(1, 18, 7)), rng.normal(size=(1, 8, 7))
        labels = np.arange(18) % 6
        base = rotation_scores(x, labels, q)
        views = rotation_scores(np.repeat(x, 4, axis=0), labels, q)
        np.testing.assert_allclose(base, views, atol=1e-11)
        q[:, 1:] += 1e3
        np.testing.assert_allclose(base[:, 0], rotation_scores(x, labels, q)[:, 0])
        with self.assertRaises(ValueError):
            rotation_scores(x, labels % 5, q)


if __name__ == "__main__":
    unittest.main()
