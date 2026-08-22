import json
import unittest
from pathlib import Path

import cv2
import pandas as pd

from scripts.render_l3_demo import build_movements


class MovementTest(unittest.TestCase):
    def test_sector_change_requires_persistence(self):
        rows = pd.DataFrame({
            "track_id": 1, "class_name": "car", "speed_kmh": 12,
            "processed_frame": range(15), "bottom_y": 1120,
            "bottom_x": range(1350, 2751, 100),
        })
        self.assertFalse(build_movements(rows.iloc[:-1])[0])
        self.assertFalse(build_movements(rows.assign(bottom_x=1350))[0])
        event, = build_movements(rows)[0]
        self.assertEqual((event.origin, event.destination, event.completion_frame),
                         ("BANER W", "BANER E", 10))


class ReplayTest(unittest.TestCase):
    def test_saved_samples(self):
        root = Path("artifacts/l3/verified")
        if not root.exists():
            self.skipTest("Run scripts/replay_l3.ps1 first")
        for start, count, vehicles, people in [(120, 50, 3, 5), (330, 25, 2, 0)]:
            folder = root / f"pulse{start}"
            data = json.loads((folder / "dashboard/data.json").read_text())
            self.assertEqual(len(data["frameSeries"]), count)
            self.assertEqual(data["kpis"]["vehicleMovements"], vehicles)
            self.assertEqual(data["kpis"]["pedestrianCrossings"], people)
            self.assertEqual(sum(data["classCounts"].values()), data["kpis"]["persistentTracksSeen"])
            self.assertEqual(sum(m["count"] for m in data["movementMatrix"]), vehicles + people)
            self.assertEqual(data["meta"]["stabilized"], start == 330)
            rows = pd.read_csv(folder / "kinematics.csv")
            for event in data["events"]:
                track = rows[(rows.track_id == event["trackId"]) & rows.kinematics_valid]
                self.assertEqual(len(track), event["observations"])
                self.assertEqual(track.loc[track.processed_frame == event["completionFrame"],
                                           "time_seconds"].item(), event["completionTimeSeconds"])
            for i, frame in enumerate(data["frameSeries"], 1):
                self.assertEqual(frame["completed"], sum(
                    event["completionFrame"] <= i for event in data["events"]
                ))
        video = cv2.VideoCapture(str(root / "intersection-pulse.mp4"))
        try:
            self.assertEqual(video.get(cv2.CAP_PROP_FPS), 5)
            self.assertTrue(all(video.read()[0] for _ in range(75)))
            self.assertFalse(video.read()[0])
        finally:
            video.release()
