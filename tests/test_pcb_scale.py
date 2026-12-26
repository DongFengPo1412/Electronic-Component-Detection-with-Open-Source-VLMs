import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pcb_agreement import revise
from pcb_scale_choice import choose, evidence
from pcb_coverage import readout
from pcb_zoom import restore, views
from pcb_scale_audit import audit


class ScaleTest(unittest.TestCase):
    def test_map(self):
        arr = Image.new("RGB", (1024, 1024))
        self.assertEqual(len(list(views(arr, 'zoom'))), 25)
        self.assertEqual(len(list(views(arr, 'base'))), 1)
        self.assertIsNone(restore('tile', (0, 0), (223, 8, 225, 12)))
        self.assertEqual(list(restore('zoom', (192, 0), (31, 8, 33, 12))), [223, 8, 225, 12])
        self.assertEqual(list(restore('zoom', (768, 768), (250, 250, 256, 256))),
                         [1018, 1018, 1024, 1024])
        with self.assertRaises(ValueError):
            restore('zoom', (193, 0), (1, 1, 2, 2))

    def test_choice(self):
        self.assertEqual(choose([], []), 'base')
        self.assertEqual(choose([], [{'score': .3}]), 'zoom')
        self.assertEqual(choose([{'score': .7}], [{'score': .7}]), 'base')
        with self.assertRaises(ValueError):
            evidence([{'score': float('nan')}])

    def test_rare(self):
        self.assertEqual(revise('ic', 'diode', 'diode'), 'diode')
        self.assertEqual(revise('ic', 'diode', 'inductor'), 'ic')
        self.assertEqual(revise('diode', 'ic', 'ic'), 'diode')

    def test_readout(self):
        x = np.column_stack([np.eye(6), np.ones(6)])
        y = np.arange(6)
        pred = readout(x, y, x, 6)
        np.testing.assert_array_equal(pred.argmax(1), y)
        np.testing.assert_allclose(readout(np.repeat(x, 2, 0), y.repeat(2), x, 6), pred)
        np.testing.assert_allclose(readout(x, y, x[:1], 6), pred[:1])
        with self.assertRaises(ValueError):
            readout(x[:-1], y[:-1], x, 5)

    def test_artifacts(self):
        self.assertEqual(audit(Path(__file__).resolve().parents[1] / "docs/development/scale"), 13)
