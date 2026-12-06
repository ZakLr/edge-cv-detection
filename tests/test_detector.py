"""Unit + integration tests for the edge detection demo.

Run:  python -m unittest discover tests -v   (from the demo folder)
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detector import Detector, iou  # noqa: E402

MODEL = ROOT / "models" / "ssd_mobilenet_v1_10.onnx"
BUS = ROOT / "data" / "bus.jpg"


@unittest.skipUnless(MODEL.exists(), "model not downloaded yet")
class TestDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.det = Detector(MODEL)
        cls.bus = cv2.imread(str(BUS))

    def test_loads_and_detects(self):
        dets = self.det.detect(self.bus, score_threshold=0.25)
        self.assertGreater(len(dets), 0, "no detections on bus.jpg")
        for d in dets:
            self.assertIn("box", d)
            self.assertIn("class_name", d)
            x1, y1, x2, y2 = d["box"]
            self.assertLess(x1, x2)
            self.assertLess(y1, y2)

    def test_scores_in_unit_range(self):
        dets = self.det.detect(self.bus, score_threshold=0.05)
        for d in dets:
            self.assertGreaterEqual(d["score"], 0.0)
            self.assertLessEqual(d["score"], 1.0)

    def test_boxes_within_image(self):
        h, w = self.bus.shape[:2]
        for d in self.det.detect(self.bus, score_threshold=0.05):
            x1, y1, x2, y2 = d["box"]
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, w)
            self.assertLessEqual(y2, h)

    def test_deterministic(self):
        a = self.det.detect(self.bus, score_threshold=0.25)
        b = self.det.detect(self.bus, score_threshold=0.25)
        self.assertEqual(a, b)


class TestIoU(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_disjoint_boxes(self):
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_half_overlap(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 5]), 0.5)


if __name__ == "__main__":
    unittest.main()
