"""Contracts at the shared detector, kinematics and road-analysis boundaries."""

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

from scripts.check_level_replay import check as check_replay
from scripts.visual_queue_check import check
from video_intelligence import l4, pipeline
from video_intelligence.shared.level_config import L4Config
from video_intelligence.shared.level_inputs import digest, registered_samples
from video_intelligence.tracking.motorcycles import link
from video_intelligence.tracking.tiled import Capture, Registration


class MotorcycleTests(unittest.TestCase):
    def test_missing_ticks_connect_only_when_both_ends_agree(self):
        for gap in (1, 2, 3):
            ticks = np.r_[0:3, 3 + gap : 6 + gap]
            xy = np.column_stack((ticks * 10, ticks * 0))
            confidence = np.tile([0.16, 0.7, 0.17], 2)
            ids = link(ticks, xy, confidence, 0.35)
            self.assertEqual(len(ids), 6)
            self.assertTrue((ids > 0).all())
            self.assertEqual(len(set(ids)), 1 if gap <= 2 else 2)
            xy[-3:] = xy[-3:][::-1]
            self.assertEqual(len(set(link(ticks, xy, confidence, 0.35))), 2)

    def test_ambiguous_bridge_keeps_distinct_ids(self):
        ticks = np.array([0, 1, 2, 4, 4, 5, 5, 6, 6])
        xy = np.column_stack((ticks * 10, [0, 0, 0, 3, -3, 3, -3, 3, -3]))
        ids = link(ticks, xy, np.full(len(ticks), 0.5), 0.35)
        self.assertEqual(len(set(ids)), 3)
        self.assertNotIn(ids[0], ids[3:])
        self.assertEqual(len(set(zip(ticks, ids, strict=True))), len(ids))

    def test_inconsistent_or_entirely_weak_motion_is_not_a_track(self):
        ticks = np.arange(3)
        xy = np.array([[10, 0], [20, 0], [30, 0]])
        self.assertFalse(link(ticks, xy, np.full(3, 0.2), 0.35).any())
        xy[2] = [5, 0]
        self.assertFalse(link(ticks, xy, np.full(3, 0.8), 0.35).any())


def capture_window():
    r = L4Config.load().recording
    # The camera moves in the opposite direction to the first car's box.
    # Its stabilized speed must be zero. The short track has no valid speed.
    alignment, detections, native = [], [], []
    for t in range(10):
        f = t * r.stride
        alignment.append([f, 500, 0.2, 1, 0, -t * 2, 0, 1, 0, 0, 0, 1])

        def add(x, kind, confidence, track=None, smoothed=None, frame=f):
            box = [frame, x, 1080, x + 40, 1120, confidence]
            if track:
                native.append(
                    [
                        *box,
                        kind if smoothed is None else smoothed,
                        track,
                        len(detections),
                    ]
                )
            detections.append([*box, kind])

        add(1320 + 2 * t, 0, 0.92, 1)
        if t != 3:
            add(2030 + 10 * t, 1, 0.7, 2, 2 if t == 2 else 1)
        if t == 1:
            add(1320 + 2 * t, 2, 0.46, 3)
            add(1321 + 2 * t, 2, 0.58, 4)
            add(2040, 0, 0.53, 5)
    return Capture(
        r,
        ["car", "motorcycle", "van"],
        {"source": "synthetic"},
        np.array(alignment),
        np.array(detections),
        np.array(native),
    )


class SharedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.capture = capture_window()
        self.srt = self.root / "poses.srt"
        self.dest = self.root / "analysis"
        self.telemetry(reference=True)

    def telemetry(self, reference):
        ticks = [f"00:00:0{i // 5},{(i % 5) * 200:03d}" for i in range(10)]
        if reference:
            ticks.append("00:05:30,000")
        self.srt.write_text(
            "".join(
                f"{i}\n{time} --> {time}\n"
                "[focal_len: 24] [dzoom_ratio: 1] [latitude: 18.5] [longitude: 73.7] "
                "[rel_alt: 100] gb_yaw: 0 gb_pitch: -90 gb_roll: 0\n\n"
                for i, time in enumerate(ticks, 1)
            )
        )

    def test_one_owner_per_exact_proposal_without_suppressing_neighbours(self):
        linked = self.capture.tracks("linked")
        native = self.capture.tracks("fasttrack")
        self.assertEqual(len(native), 22)
        self.assertEqual(len(linked), 20)
        self.assertEqual(set(linked[linked.source_frame == 6].track_id), {1, 4, 6})
        self.assertEqual(set(linked[linked.source_frame == 12].track_id), {1, 6})
        self.assertEqual(set(linked[linked.source_frame == 18].track_id), {1})
        self.assertEqual(set(linked[linked.class_name == "motorcycle"].track_id), {6})
        pd.testing.assert_frame_equal(native, self.capture.tracks("fasttrack"))

    def test_no_reference_observation_needed_and_export_is_portable(self):
        manifest = pipeline.run(self.capture, self.srt, self.dest)
        moved = self.root / "relocated"
        self.dest.rename(moved)
        source = moved / "kinematics.csv"
        kin = pd.read_csv(source)
        self.assertNotIn(self.capture.recording.reference, set(kin.source_frame))
        self.assertEqual(manifest["valid_speeds"], 19)
        self.assertTrue(kin.loc[kin.track_id == 1, "speed_kmh"].eq(0).all())
        self.assertTrue(kin.loc[kin.track_id == 6, "speed_kmh"].gt(0).all())
        self.assertEqual(
            json.loads((moved / "l3/l3_analysis.json").read_text())["sha256"][0],
            digest(source),
        )
        bindings = pd.read_csv(moved / "l4/bindings.csv")
        np.testing.assert_array_equal(
            bindings[["frame", "id"]], kin[["source_frame", "track_id"]]
        )
        np.testing.assert_allclose(
            bindings.estimated_kmh,
            kin.speed_kmh.where(kin.kinematics_valid),
            equal_nan=True,
        )
        self.assertTrue(bindings.loc[bindings.id == 4, "estimated_kmh"].isna().all())
        first = next(registered_samples(source))
        self.assertEqual(first.frame.observations[0][2:], (1340 / 3, 1100 / 3))
        l4.run(source, self.root / "replay")
        self.assertEqual(
            digest(moved / "l4/bindings.csv"), digest(self.root / "replay/bindings.csv")
        )
        cached = Capture.load(moved / "capture.npz", self.capture.recording)
        pd.testing.assert_frame_equal(
            cached.tracks("linked"), self.capture.tracks("linked")
        )

    def test_empty_edge_ticks_still_advance_the_queue_clock(self):
        rows = self.capture.native
        capture = replace(
            self.capture, native=rows[(rows[:, 0] > 0) & (rows[:, 0] < 54)]
        )
        pipeline.run(capture, self.srt, self.dest, "fasttrack")
        samples = list(registered_samples(self.dest / "kinematics.csv"))
        self.assertEqual([s.frame.number for s in samples], list(range(0, 60, 6)))
        for tick in (samples[0], samples[-1]):
            self.assertFalse(tick.frame.observations)
            self.assertEqual(tick.speeds, {})

    def test_shared_replay_selects_both_downstream_methods(self):
        self.capture.save(self.root / "window.npz")
        args = [
            "pipeline",
            "--capture",
            str(self.root / "window.npz"),
            "--telemetry",
            str(self.srt),
            "--output-dir",
            str(self.dest),
            "--tracking",
            "linked",
            "--vehicle-labels",
            "tracker",
            "--movement-method",
            "median",
            "--queue-method",
            "arrival",
        ]
        with patch("sys.argv", args), redirect_stdout(StringIO()):
            pipeline.main()
        manifest = json.loads((self.dest / "run.json").read_text())
        handoff = json.loads((self.dest / "l3/l3_analysis.json").read_text())["data"]
        self.assertEqual(manifest["movement_method"], "median")
        self.assertEqual(manifest["queue_method"], "arrival")
        self.assertEqual(handoff["meta"]["movementMethod"], "median")
        self.assertEqual(handoff["meta"]["queueMethod"], "arrival")
        decisions = self.dest / "l4/queue_decisions.csv"
        self.assertEqual(
            manifest["sha256"]["l4/queue_decisions.csv"], digest(decisions)
        )
        rows = pd.read_csv(decisions)
        self.assertEqual(len(rows), manifest["observations"])
        self.assertTrue(rows.arrival.notna().all())
        self.assertTrue(rows.extension.isna().all())
        self.assertFalse(handoff["events"])

    def test_replay_audit_rejects_partial_or_stale_results(self):
        before, after = self.root / "before", self.root / "after"
        before.mkdir()
        after.mkdir()
        pipeline.run(self.capture, self.srt, before / "clip")
        with self.assertRaisesRegex(ValueError, "window sets"):
            check_replay(after, before)
        pipeline.run(self.capture, self.srt, after / "clip")
        report = check_replay(after, before)
        self.assertEqual(report["windows"], 1)
        self.assertEqual(report["movements"], 0)
        (before / "clip/l4/queues.geojson").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Different from baseline"):
            check_replay(after, before)
        (after / "clip/l4/queue_decisions.csv").write_text("frame,id,queue\n")
        with self.assertRaisesRegex(ValueError, "modified export"):
            check_replay(after)

    def test_fallback_changes_only_presentation_on_the_same_capture(self):
        # The camera-stabilized lead track is too small for a rickshaw.
        capture = replace(self.capture, names=["tricycle", "motorcycle", "van"])
        control = self.root / "control"
        pipeline.run(capture, self.srt, control, vehicle_labels="tracker")
        pipeline.run(capture, self.srt, self.dest, vehicle_labels="compact")
        before, after = [
            pd.read_csv(d / "kinematics.csv") for d in (control, self.dest)
        ]
        self.assertTrue(before[before.track_id == 1].display_class.eq("tricycle").all())
        self.assertTrue(after[after.track_id == 1].display_class.eq("car").all())
        evidence = before.columns.difference(["display_class", "display_basis"])
        pd.testing.assert_frame_equal(
            before[evidence], after[evidence], check_exact=True
        )
        for path in (
            "l3/frame_metrics.csv",
            "l3/movement_events.csv",
            "l4/bindings.csv",
        ):
            self.assertEqual(digest(control / path), digest(self.dest / path), path)

    def test_rejected_speed_never_falls_back_to_a_band_estimate(self):
        # A moving track inside one surveyed band: the legacy path does have
        # enough history to estimate speed independently at the rejected tick.
        ticks = np.arange(10)
        kin = pd.DataFrame(
            {
                "video": self.capture.recording.video,
                "source_frame": ticks * 6,
                "track_id": 1,
                "class_name": "car",
                "center_x": 2509 + 25 * ticks,
                "center_y": 686 - 14.7 * ticks,
            }
        )
        source = self.root / "track.csv"
        transforms = self.root / "h.txt"
        np.savetxt(
            transforms,
            np.column_stack((ticks * 6, np.tile(np.eye(3).ravel(), (10, 1)))),
            delimiter=",",
        )
        kin.to_csv(source, index=False)
        l4.run(source, self.dest, transforms=transforms)
        legacy = pd.read_csv(self.dest / "bindings.csv")
        self.assertGreater(legacy.estimated_kmh.iloc[-1], 0)
        kin["speed_kmh"] = 0.0
        kin["kinematics_valid"] = True
        kin.loc[9, "kinematics_valid"] = False
        kin.loc[9, "speed_kmh"] = 175.0
        kin.to_csv(source, index=False)
        out = self.root / "map"
        l4.run(source, out, transforms=transforms)
        rows = pd.read_csv(out / "bindings.csv")
        self.assertEqual(rows.estimated_kmh.iloc[-2], 0)
        self.assertTrue(np.isnan(rows.estimated_kmh.iloc[-1]))
        kin.loc[9, "kinematics_valid"] = True
        kin.loc[9, "speed_kmh"] = np.nan
        kin.to_csv(source, index=False)
        with self.assertRaisesRegex(ValueError, "Invalid L2 speed"):
            l4.run(source, self.root / "bad", transforms=transforms)
        self.assertFalse((self.root / "bad").exists())

    def test_review_does_not_count_the_same_mark_in_two_windows(self):
        first, second = self.root / "a.jsonl", self.root / "b.jsonl"
        first.write_text('[12, [[1, "car", 40, 90]]]\n')
        second.write_text('[120, [[1, "car", 40, 90]]]\n')
        labels = self.root / "labels.json"
        labels.write_text(
            json.dumps(
                {
                    "radius_px": 14,
                    "frames": [
                        {"frame": f, "positive": [], "negative": [[40, 90]]}
                        for f in (12, 120)
                    ],
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "two windows"):
            check(first, labels, self.dest, None, windows=[second, first])
        self.assertFalse(self.dest.exists())

    def test_wrong_reference_and_stale_proposal_fail_closed(self):
        self.telemetry(reference=False)
        with self.assertRaisesRegex(ValueError, "reference"):
            pipeline.run(self.capture, self.srt, self.dest)
        self.assertFalse(self.dest.exists())
        path = self.root / "test.npz"
        self.capture.save(path)
        with self.assertRaisesRegex(ValueError, "recording"):
            Capture.load(path, replace(self.capture.recording, reference=0))
        bad = self.capture.native.copy()
        bad[1, 8] = bad[0, 8]
        with self.assertRaisesRegex(ValueError, "detector index"):
            replace(self.capture, native=bad)

    def test_registration_maps_current_native_pixels_to_the_reference(self):
        rng = np.random.default_rng(14)
        ref = rng.integers(0, 256, (900, 1600, 3), dtype=np.uint8)
        shift = np.float32([[1, 0, 12], [0, 1, -6]])
        cur = cv2.warpAffine(ref, shift, (1600, 900))
        mask = [np.int32([[600, 310], [900, 310], [900, 580], [600, 580]])]
        cur[310:580, 600:900] = 0
        h, _, error = Registration(ref, mask).estimate(cur, 6)
        pt = h @ [812, 444, 1]
        np.testing.assert_allclose(pt[:2] / pt[2], [800, 450], atol=0.5)
        self.assertLess(error, 1)


if __name__ == "__main__":
    unittest.main()
