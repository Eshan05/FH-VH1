import unittest

import pandas as pd

from scripts.compare_levels import score
from video_intelligence.l4 import band_speed
from video_intelligence.analysis.movements import build_movements


class Regression(unittest.TestCase):
    def test_interrupted_crossing(self):
        d = pd.DataFrame(
            {
                "track_id": 1,
                "class_name": "car",
                "speed_kmh": 0,
                "processed_frame": range(15),
                "bottom_y": 1120,
                "bottom_x": [1350] * 8 + [2750] * 7,
            }
        )
        for method in ("endpoint", "median"):
            self.assertTrue(build_movements(d, method)[0])
            for broken in (
                d.assign(segment_id=[0] * 8 + [1] * 7),
                d.assign(processed_frame=[*range(8), *range(100, 107)]),
            ):
                self.assertFalse(build_movements(broken, method)[0])

    def test_band_return_restarts_speed(self):
        d = pd.DataFrame(
            {
                "id": 1,
                "piece": 1,
                "band": list("AABAAAAAA"),
                "east": range(9),
                "north": 0,
            }
        )
        self.assertEqual(band_speed(d).notna().tolist(), [False] * 8 + [True])

    def test_partial_labels(self):
        cases = [
            {"track_id": i, "frame": 0, "arm": "W", "expected": i < 3}
            for i in range(1, 5)
        ]
        self.assertEqual(
            score("l4", [{"frame": 0, "arm": "W", "ids": [1, 3, 5]}], cases),
            {"tp": 1, "fp": 1, "fn": 1, "tn": 1},
        )
        case = {"track_id": 1, "origin": "W", "destination": "E", "expected": True}
        self.assertEqual(score("l3", [case], [case])["tp"], 1)
