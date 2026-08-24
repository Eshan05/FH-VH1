"""Non-Baner topology, queue lifecycle and streaming export contracts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.compare_levels import compare
from video_intelligence.l4 import run
from video_intelligence.shared.level_config import DEFAULT_PROFILE, L4Config
from video_intelligence.shared.level_inputs import registered_frames
from video_intelligence.analysis.queue_methods import QUEUE_METHODS, QueueMethod
from video_intelligence.shared.road_geometry import RoadGeometry


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root / "profile.json"
        self.source = self.root / "in.jsonl"
        profile = json.loads(DEFAULT_PROFILE.read_text())
        profile.update(
            nominal_fps=10,
            seconds_per_nominal_second=1,
            stride=2,
            scale=1,
            roads={"Depot access": {"inbound": "toward", "outbound": "away"}},
            band_regions={"strip-A": "toward"},
            geometry="road.json",
        )
        self.profile.write_text(json.dumps(profile))
        inbound = [[0, 0], [64, 0], [64, 320], [0, 320]]
        geometry = {
            "T": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "origin": [0, 0],
            "radius": 6378137,
            "arms": {
                "toward": inbound,
                "away": [[160, 350], [96, 350], [96, 0], [160, 0]],
            },
            "bands": [
                {"key": "strip-A", "axis": [[32, 0], [32, 320]], "ring": inbound}
            ],
        }
        (self.root / "road.json").write_text(json.dumps(geometry))
        self.config = L4Config.load(self.profile)
        self.source.write_text(
            "".join(
                json.dumps([f, [[1, "car", 12, y], [2, "van", 14, y + 30]]]) + "\n"
                for f in range(0, 25, 2)
                for y in [min(100, 50 + f * 5)]
            )
        )

    def test_each_strategy_starts_fresh_and_uses_calibrated_names(self):
        alternate = RoadGeometry(self.config)
        default = RoadGeometry(L4Config.load())
        for name, method in QUEUE_METHODS.items():
            with self.subTest(method=name):
                short = method.start(alternate)
                normal = method.start(alternate)
                other = method.start(default)
                for frame in registered_frames(self.source, config=self.config):
                    f, obs = frame
                    group = normal.step(f, obs)
                    self.assertEqual(group, {"toward": {1, 2}} if f >= 20 else {})
                    self.assertFalse(other.step(f, obs))
                    if f >= 20:
                        self.assertFalse(short.step(f, obs))
                dest = self.root / name
                summary = run(self.source, dest, name, config=self.config)
                self.assertEqual(summary["frames"], 13)
                rows = pd.read_csv(dest / "bindings.csv")
                queued = rows[rows.queue.notna()]
                self.assertEqual(len(queued), 6)
                self.assertEqual(set(queued.approach), {"Depot access"})
                self.assertEqual(set(queued.band), {"strip-A"})
                self.assertEqual(set(queued.estimated_kmh), {0})
                decisions = pd.read_csv(dest / "queue_decisions.csv")
                pd.testing.assert_frame_equal(
                    decisions[["frame", "id", "queue"]], rows[["frame", "id", "queue"]]
                )
                self.assertIn("insufficient history", decisions.iloc[0].arrival)
                self.assertIn("slow pair", decisions.iloc[-1].arrival)
                if name == "continuity":
                    self.assertTrue(decisions.extension.notna().all())
                else:
                    self.assertTrue(decisions.extension.isna().all())

    def test_methods_share_one_stream_not_state(self):
        class Empty:
            def __init__(self, geometry):
                self.seen = 0

            def step(self, f, obs):
                self.seen += 1
                return {"toward": {1, 2}} if self.seen == 1 else {}

        with patch.dict(QUEUE_METHODS, {"first": QueueMethod(Empty)}):
            result = compare(
                "l4", self.source, self.root / "compare", profile=self.profile
            )
            self.assertEqual(result["first"]["member_observations"], 2)
            self.assertEqual(result["continuity"]["member_observations"], 6)
            summary = run(
                self.source, self.root / "custom", "first", config=self.config
            )
            self.assertEqual(summary["spans"], 0)  # larger than the configured gap
            decisions = pd.read_csv(self.root / "custom/queue_decisions.csv")
            self.assertEqual(decisions.queue.notna().sum(), 2)
            self.assertTrue(decisions[["arrival", "extension"]].isna().all().all())

    def test_late_failure_never_publishes_an_incomplete_run(self):
        dest = self.root / "map"
        with self.source.open("a") as fp:
            fp.write("[28, []]\n")
        with self.assertRaisesRegex(ValueError, "cadence"):
            run(self.source, dest, config=self.config)
        self.assertFalse(dest.exists())

    def test_structural_geometry_errors_fail_before_export(self):
        self.config.band_regions["strip-A"] = "missing"
        with self.assertRaisesRegex(ValueError, "region"):
            RoadGeometry(self.config)
