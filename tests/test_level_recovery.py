"""Association and presentation contracts on small, camera-independent trajectories."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from video_intelligence.shared.level_config import L4Config
from video_intelligence.tracking.tiled import TRACKING, Capture
from video_intelligence.tracking.vehicle_labels import LABEL_METHODS, present

NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "van", "tricycle"]


def capture(proposals):
    recording = L4Config.load().recording
    raw, native = [], []
    for t, x, name, confidence, identity in sorted(proposals):
        row = [t * recording.stride, x, 600, x + 60, 645, confidence, NAMES.index(name)]
        if identity:
            native.append([*row, identity, len(raw)])
        raw.append(row)
    poses = [
        [f, 100, 0.2, *np.eye(3).ravel()]
        for f in range(0, raw[-1][0] + 1, recording.stride)
    ]
    return Capture(
        recording,
        NAMES,
        {},
        np.array(poses),
        np.array(raw),
        np.array(native).reshape(-1, 9),
    )


class RecoveryTests(unittest.TestCase):
    def test_supported_weak_middle_retains_source_and_leaves_hole_empty(self):
        cap = capture(
            (
                t,
                600 + 30 * t,
                ("car", "van", "tricycle")[t % 3],
                0.6 if t <= 2 or t >= 10 else 0.15,
                7 if t <= 2 else 8 if t >= 10 else None,
            )
            for t in range(13)
            if t != 5
        )
        before = cap.tracks("linked")
        result = cap.tracks("reconciled")
        self.assertEqual(set(result.track_id), {7})
        np.testing.assert_array_equal(result.source_frame, cap.detections[:, 0])
        np.testing.assert_array_equal(result.detection_index, np.arange(12))
        self.assertEqual(set(result.detector_class_name), {"car", "van", "tricycle"})
        pd.testing.assert_frame_equal(before, cap.tracks("linked"))

    def test_no_recovery_from_clutter_or_duplicate_proposals(self):
        proposals = []
        for t in range(14):
            x = 600 + 30 * t
            proposals.extend(
                [
                    (t, 150, "car", 0.88, None),  # parked
                    (t, x, "motorcycle", 0.7, None),
                    (t, x, "car", 0.9, None),  # same detector box as rider
                    (t, x + 4, "van", 0.72, None),  # near-duplicate
                    (t, x + 750, "tricycle", 0.6 if t in (0, 13) else 0.15, None),
                ]
            )
        cap = capture(proposals)
        result = cap.tracks("reconciled")
        self.assertEqual(set(result.class_name), {"motorcycle"})
        pd.testing.assert_frame_equal(result, cap.tracks("linked"))

    def test_reassign_only_isolated_evidence_inside_a_continuous_path(self):
        for protected in (False, True):
            with self.subTest(continuous_owner=protected):
                proposals = [
                    (t, 600 + 30 * t, "car", 0.8, {0: 7, 6: 41}.get(t))
                    for t in range(13)
                ]
                proposals.append((0, 100, "car", 0.8, 41))
                if protected:
                    proposals.append((1, 130, "car", 0.8, 41))
                cap = capture(proposals)
                result = cap.tracks("reconciled")
                control = cap.tracks("sustained")
                self.assertEqual(
                    set(result.detection_index), set(control.detection_index)
                )
                self.assertTrue(result[result.x1 < 600].track_id.eq(41).all())
                if protected:
                    pd.testing.assert_frame_equal(control, result)
                else:
                    self.assertEqual(set(result[result.x1 >= 600].track_id), {7})

    def test_plugin_cannot_assign_one_measurement_to_two_ids(self):
        cap = capture([(0, 300, "car", 0.7, 1)])
        bad = np.repeat(cap.native, 2, axis=0)
        bad[1, 7] = 2
        with (
            patch.dict(TRACKING, example=lambda _: bad),
            self.assertRaisesRegex(ValueError, "detector index"),
        ):
            cap.tracks("example")


class VehicleLabelTests(unittest.TestCase):
    def label(self, cap, meters_per_px=0.045):
        scale = cap.recording.scale * meters_per_px
        geometry = SimpleNamespace(geo=np.diag([scale, scale, 1]))
        tracks = cap.tracks("fasttrack")
        evidence = tracks.copy()
        result = present(tracks, cap, geometry, "compact")
        pd.testing.assert_frame_equal(evidence, result[evidence.columns])
        return result

    def test_disagreement_defaults_to_car_without_overwriting_evidence(self):
        cap = capture(
            (t, 500 + 30 * t, name, 0.7, identity)
            for t in range(3)
            for name, identity in [("car", None), ("tricycle", 11)]
        )
        result = self.label(cap)
        self.assertTrue(result.display_class.eq("car").all())
        self.assertTrue(result.display_basis.eq("ambiguous").all())
        self.assertTrue(result.class_name.eq("tricycle").all())
        self.assertTrue(result.detector_class_name.eq("tricycle").all())

    def test_size_uses_calibration_not_pixel_width(self):
        cap = capture((t, 500 + 30 * t, "van", 0.7, 11) for t in range(8))
        small = self.label(cap)
        self.assertTrue(small.display_class.eq("tricycle").all())
        self.assertTrue(small.display_basis.eq("compact").all())
        self.assertTrue(self.label(cap, 0.075).display_class.eq("van").all())

    def test_one_vote_cannot_confirm_a_rickshaw(self):
        cap = capture([(0, 500, "tricycle", 0.52, 4)])
        row = self.label(cap).iloc[0]
        self.assertEqual((row.display_class, row.display_basis), ("car", "ambiguous"))

    def test_uncontested_detector_votes_and_non_light_ids(self):
        cap = capture(
            (t, x, name, 0.7, identity)
            for t in range(3)
            for x, name, identity in [(300, "tricycle", 1), (600, "motorcycle", 2)]
        )
        result = self.label(cap)
        self.assertTrue(result[result.track_id == 1].display_basis.eq("detector").all())
        self.assertTrue(
            result[result.track_id == 2].display_class.eq("motorcycle").all()
        )

    def test_scooter_sized_evidence_needs_motion_not_just_a_small_box(self):
        cap = capture(
            (t, x, "car", 0.75, identity)
            for t in range(8)
            for x, identity in [(300 + t * 30, 1), (850, 2)]
        )
        result = self.label(cap, 0.026)
        self.assertTrue(
            result[result.track_id == 1].display_class.eq("motorcycle").all()
        )
        self.assertTrue(result[result.track_id == 2].display_class.eq("car").all())
        self.assertTrue(result.class_name.eq("car").all())

    def test_plugin_cannot_drop_or_overwrite_evidence(self):
        cap = capture([(0, 300, "car", 0.7, 1)])
        tracks = cap.tracks("fasttrack")
        for invalid in (
            tracks.iloc[:0],
            tracks.assign(display_class="car", display_basis="test"),
        ):
            with (
                patch.dict(LABEL_METHODS, example=lambda *_, result=invalid: result),
                self.assertRaises(ValueError),
            ):
                present(tracks, cap, None, "example")
