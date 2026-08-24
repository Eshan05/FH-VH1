import json
import unittest
from pathlib import Path

import numpy as np

from video_intelligence.analysis.movements import MOVEMENT_METHODS
from video_intelligence.analysis.queue_methods import QUEUE_METHODS


class LevelMethods(unittest.TestCase):
    def test_endpoint_outlier(self):
        points = np.array(
            [
                [3200, 1120],
                [900, 1120],
                [1000, 1120],
                [3000, 1120],
                [3100, 1120],
                [3200, 1120],
            ]
        )
        self.assertEqual(MOVEMENT_METHODS["endpoint"](points), (1, 1))
        self.assertEqual(MOVEMENT_METHODS["median"](points), (0, 1))

    def test_boundary_regression(self):
        source = (
            Path(__file__).resolve().parents[1]
            / ".experiments/spatial-grounding/transfer-oblique/junction_full.jsonl"
        )
        if not source.exists():
            self.skipTest("Optional full Intersection replay not present")
        frames = [
            row
            for row in map(json.loads, source.read_text().splitlines())
            if row[0] >= 10410
        ]
        before = QUEUE_METHODS["arrival"](frames)
        after = QUEUE_METHODS["continuity"](frames)
        self.assertEqual(before.keys(), after.keys())
        group = after[11964]["UR in"]
        self.assertTrue({1998, 2015, 2028, 2060, 2056, 2100} <= group)
        self.assertNotIn(2121, group)
        self.assertTrue(before[11964]["UR in"] < group)
        self.assertFalse(QUEUE_METHODS["continuity"](frames[-2:]))
