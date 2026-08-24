"""Exercise the actual CSV -> analysis -> static dashboard handoff."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from video_intelligence import l3, l3_dashboard
from video_intelligence.shared.level_config import DEFAULT_PROFILE, L3Config
from video_intelligence.analysis.movements import MOVEMENT_METHODS


def invoke(module, *args):
    with (
        patch("sys.argv", [module.__name__, *map(str, args)]),
        redirect_stdout(StringIO()),
    ):
        module.main()


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "kinematics.csv"
        self.image = self.root / "frame.jpg"
        cv2.imwrite(str(self.image), np.zeros((90, 160, 3), np.uint8))
        self.result = self.root / "result"
        self.dashboard = self.root / "dashboard"
        self.rows = pd.DataFrame(
            {
                "track_id": 7,
                "class_name": "car",
                "processed_frame": range(1, 18),
                "source_frame": np.arange(17) * 6,
                "time_seconds": np.arange(17) / 5,
                "bottom_x": [3300, 3400, *range(1350, 2751, 100)],
                "bottom_y": 1120,
                "speed_kmh": 2,
                "kinematics_valid": True,
                "segment_id": [0, 0] + [1] * 15,
            }
        )

    def run_analysis(self, *extra):
        self.rows.to_csv(self.source, index=False)
        invoke(l3, self.source, "--output-dir", self.result, *extra)

    def build(self):
        invoke(
            l3_dashboard,
            self.source,
            self.result / "movement_events.csv",
            self.result / "frame_metrics.csv",
            self.image,
            "--output-dir",
            self.dashboard,
        )
        return json.loads((self.dashboard / "data.json").read_text())

    def test_only_selected_piece_is_drawn(self):
        self.run_analysis()
        (event,) = self.build()["events"]
        self.assertEqual(event["observations"], 15)
        self.assertEqual(event["completionTimeSeconds"], 2.4)
        self.assertEqual(event["points"][0], [1350, 1120])
        self.assertEqual(event["points"][-1], [2750, 1120])
        self.assertEqual([s["index"] for s in event["samples"]], list(range(2, 17)))
        self.assertNotIn("queue", event["samples"][0])
        self.assertIsNone(event["samples"][0]["detector"])

    def test_inspection_joins_only_the_qualifying_piece_by_source_frame_and_id(self):
        both = self.rows.assign(
            detector_class_name="van", display_class="car", display_basis="ambiguous"
        )
        other = both.assign(
            track_id=22, display_class="tricycle", display_basis="compact"
        )
        short = both.iloc[:4].assign(track_id=99)
        data = pd.concat([both, other, short], ignore_index=True)
        result = l3.analyze(data)
        path = self.root / "queue_decisions.csv"
        decisions = pd.DataFrame(
            {
                "frame": data.source_frame,
                "id": data.track_id,
                "queue": "",
                "arrival": "insufficient history",
                "extension": "",
            }
        )
        decisions.loc[(decisions.id == 22) & (decisions.frame == 72), "queue"] = (
            "toward"
        )
        decisions = decisions.iloc[::-1]
        decisions.to_csv(path, index=False)
        payload = l3_dashboard.dashboard_data(result, data, ("arrival", path))
        first, second = payload["events"]
        self.assertEqual((first["trackId"], second["trackId"]), (7, 22))
        self.assertEqual(first["completionFrame"], second["completionFrame"])
        self.assertEqual(payload["frameSeries"][12]["completed"], 2)
        sample = second["samples"][10]
        self.assertEqual(payload["frameSeries"][sample["index"]]["sourceFrame"], 72)
        self.assertEqual(sample["detector"], "van")
        self.assertEqual(sample["tracker"], "car")
        self.assertEqual(sample["display"], "tricycle")
        self.assertEqual(sample["queue"]["region"], "toward")
        self.assertEqual(first["samples"][10]["queue"]["region"], "")
        self.assertEqual(first["samples"][10]["basis"], "ambiguous")
        decisions[decisions.id != 22].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Missing queue"):
            l3_dashboard.dashboard_data(result, data, ("arrival", path))
        pd.concat([decisions, decisions]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate queue"):
            l3_dashboard.dashboard_data(result, data, ("arrival", path))

    def test_display_override_is_not_an_edit_to_the_movement_ledger(self):
        self.rows = self.rows.assign(
            class_name="tricycle", display_class="car", display_basis="ambiguous"
        )
        self.run_analysis()
        data = self.build()
        self.assertEqual(data["events"][0]["className"], "car")
        self.assertEqual(data["classCounts"], {"car": 1})
        ledger = pd.read_csv(self.result / "movement_events.csv")
        self.assertEqual(ledger.class_name.tolist(), ["tricycle"])

    def test_simultaneous_crossings_survive_a_720p_video_round_trip(self):
        source = self.root / "approach.avi"
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 360)
        )
        try:
            self.assertTrue(writer.isOpened())
            for i in range(20):
                writer.write(np.full((360, 640, 3), 40 + i * 6, np.uint8))
        finally:
            writer.release()
        profile = json.loads(DEFAULT_PROFILE.read_text())
        profile.update(
            width=640,
            height=360,
            stride=1,
            frames=20,
            reference=0,
            nominal_fps=5,
            seconds_per_nominal_second=1,
            center=[320, 180],
            arms={"West": [-1, 0], "East": [1, 0]},
        )
        profile["movement_criteria"].update(minimum_endpoint_radius_pixels=130)
        config = self.root / "profile.json"
        config.write_text(json.dumps(profile))
        x = 80 + np.arange(20) * 26
        rows = pd.concat(
            [
                pd.DataFrame(
                    {
                        "track_id": i,
                        "class_name": "car",
                        "speed_kmh": 16,
                        "kinematics_valid": True,
                        "processed_frame": np.arange(20) + 1,
                        "source_frame": np.arange(20),
                        "time_seconds": np.arange(20) / 5,
                        "bottom_x": x,
                        "bottom_y": y,
                        "x1": x - 10,
                        "x2": x + 10,
                        "y1": y - 12,
                        "y2": y,
                    }
                )
                for i, y in [(10, 157), (20, 203)]
            ]
        )
        rows.to_csv(self.source, index=False)
        movie = self.result / "replay.mp4"
        invoke(
            l3,
            source,
            self.source,
            "--profile",
            config,
            "--output",
            movie,
            "--width",
            1280,
            "--max-detail-tracks",
            0,
            "--fps",
            10,
        )
        invoke(
            l3_dashboard,
            "--analysis",
            self.result / "l3_analysis.json",
            self.result / "reference.jpg",
            "--video",
            movie,
            "--source-video",
            source,
            "--output-dir",
            self.dashboard,
        )
        payload = json.loads((self.dashboard / "data.json").read_text())
        self.assertEqual(len(payload["events"]), 2)
        self.assertEqual(
            len(list((self.dashboard / "assets/frames").glob("*.jpg"))), 20
        )
        ready = next(
            j for j, f in enumerate(payload["frameSeries"]) if f["completed"] == 2
        )
        original = cv2.imread(str(self.dashboard / f"assets/frames/{ready}.jpg"))
        self.assertAlmostEqual(original.mean(), 40 + ready * 6, delta=2)
        cap = cv2.VideoCapture(str(movie))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 20)
            cap.set(cv2.CAP_PROP_POS_FRAMES, ready)
            ok, image = cap.read()
            self.assertTrue(ok)
            self.assertEqual(image.shape[:2], (720, 1280))
            # Both banner swatches must survive encoding above the player controls.
            b, g, r = cv2.split(image[:100, 360:920])
            self.assertGreater(np.count_nonzero((b < 120) & (g > 160) & (r > 165)), 20)
            self.assertGreater(np.count_nonzero((b > 170) & (g > 160) & (r < 135)), 20)
        finally:
            cap.release()

    def test_incomplete_or_flickering_overrides_rejected(self):
        for label in (pd.NA, "tricycle"):
            with self.subTest(label=label):
                data = self.rows.assign(display_class="car")
                data.loc[3, "display_class"] = label
                with self.assertRaisesRegex(ValueError, "display override"):
                    l3.analyze(data)

    def test_legacy_inputs_use_the_same_segment(self):
        self.run_analysis()
        # Reference the CSVs under a different root, as old runs have no handoff.
        for name in ("movement_events.csv", "frame_metrics.csv"):
            (self.root / name).write_bytes((self.result / name).read_bytes())
        self.result = self.root
        (event,) = self.build()["events"]
        self.assertEqual(event["observations"], 15)
        self.assertEqual(event["completionFrame"], 13)

    def test_mixed_files_rejected(self):
        self.run_analysis()
        self.rows.assign(speed_kmh=14).to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "handoff"):
            self.build()

    def test_same_length_replay_from_a_different_window_is_rejected(self):
        self.run_analysis()
        analysis = self.result / "l3_analysis.json"
        self.result = self.root / "other"
        self.rows["source_frame"] += 300
        self.rows["time_seconds"] += 10
        self.run_analysis()
        with self.assertRaisesRegex(ValueError, "different inputs"):
            invoke(
                l3_dashboard,
                "--analysis",
                analysis,
                self.image,
                "--video",
                self.result / "pulse.mp4",
                "--output-dir",
                self.dashboard,
            )
        self.assertFalse(self.dashboard.exists())

    def test_empty_single_frame_uses_recording_and_threshold(self):
        self.rows = self.rows.iloc[:1]
        self.run_analysis()
        data = self.build()
        self.assertTrue(np.isfinite(data["meta"]["samplingFps"]))
        self.assertFalse(data["events"])
        self.assertEqual(data["kpis"]["persistentTracksSeen"], 0)
        self.assertTrue(all(row["peak"] == 0 for row in data["slowOccupancyByArm"]))

    def test_two_profiles_and_both_movement_methods(self):
        profile = json.loads(DEFAULT_PROFILE.read_text())
        profile.update(
            location="Depot",
            arms={"Arrival": [-1, 0], "Departure": [1, 0]},
            slow_kmh=3,
            vehicle_samples=2,
            width=4096,
            height=3072,
        )
        profile["movement_criteria"]["minimum_observations"] = 12
        path = self.root / "profile.json"
        path.write_text(json.dumps(profile))
        alternate = L3Config.load(path)
        default = L3Config.load()
        for method in MOVEMENT_METHODS:
            with self.subTest(method=method):
                for config, arm, slow in (
                    (default, "BANER W", 0),
                    (alternate, "Arrival", 1),
                    (default, "BANER W", 0),
                ):
                    result = l3.analyze(self.rows, method, config)
                    self.assertEqual(result.crossings[0].event.origin, arm)
                    self.assertEqual(result.frames[-1].slow, slow)
        self.rows = pd.concat(
            [self.rows, self.rows.iloc[:2].assign(track_id=8)], ignore_index=True
        )
        self.run_analysis("--profile", path, "--method", "median")
        data = self.build()
        self.assertEqual(data["events"][0]["destination"], "Departure")
        self.assertEqual(data["kpis"]["persistentTracksSeen"], 2)
        self.assertEqual(data["meta"]["imageWidth"], 4096)
        self.assertEqual(data["meta"]["slowKmh"], 3)
        self.assertEqual(data["meta"]["criteria"]["minimum_observations"], 12)
        self.assertEqual(sum(row["count"] for row in data["speedHistogram"]), 0)
        self.assertEqual(data["kpis"]["peakStoppedOrSlow"], 2)
        self.assertEqual(data["slowOccupancyByArm"][1]["peak"], 2)

    def test_rejected_track_cannot_still_contribute_a_crossing(self):
        config = replace(L3Config.load(), vehicle_samples=18)
        result = l3.analyze(self.rows, config=config)
        self.assertFalse(result.persistent)
        self.assertFalse(result.crossings)

    def test_analysis_only_does_not_rebuild_trajectories(self):
        self.run_analysis()
        with patch.object(
            l3_dashboard, "analyze", side_effect=AssertionError("recomputed")
        ):
            invoke(
                l3_dashboard,
                "--analysis",
                self.result / "l3_analysis.json",
                self.image,
                "--output-dir",
                self.dashboard,
            )
        data = json.loads((self.dashboard / "data.json").read_text())
        self.assertEqual(data["events"][0]["trackId"], 7)
        self.assertEqual(data["meta"]["movementMethod"], "endpoint")
