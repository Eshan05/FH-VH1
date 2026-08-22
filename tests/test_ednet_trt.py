import unittest
from unittest.mock import patch

import numpy as np

from video_intelligence.l1 import RoadUserDetector


class TensorRTDetectionTests(unittest.TestCase):
    @patch("video_intelligence.ednet_trt.EDNetEngine")
    def test_threshold_clipping_and_class_mapping(self, engine):
        detector = RoadUserDetector("ednet-trt", "local.engine", "0", 1280, 0.15, 0.5, 800, False)
        engine.return_value.return_value = np.array([
            [-2, 4, 1310, 12, 0.8, 9],
            [10, 4, 42, 12, 0.15, 3],
            [12, 6, 44, 18, 0.6, 1],
        ], dtype=np.float32)
        tile = np.zeros((1280, 1280, 3), dtype=np.uint8)
        result = detector._infer(tile)
        np.testing.assert_array_equal(result.boxes, [[0, 4, 1280, 12], [12, 6, 44, 18]])
        np.testing.assert_array_equal(result.classes, [3, 0])
        np.testing.assert_allclose(result.scores, [0.8, 0.6])

        engine.return_value.return_value = np.zeros((300, 6), dtype=np.float32)
        self.assertEqual(detector._infer(tile).boxes.shape, (0, 4))
