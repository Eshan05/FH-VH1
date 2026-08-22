from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from video_intelligence.l2 import (
    ProjectionConfig,
    parse_telemetry,
    project_ground_points,
    smooth_segment,
    stabilize_track_points,
)


class L2ProjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ProjectionConfig(telemetry_median_window=3, position_smoothing_window=7)

    def test_nadir_center_projects_below_camera(self) -> None:
        data = pd.DataFrame(
            [
                {
                    "latitude": 18.5,
                    "longitude": 73.7,
                    "relative_altitude_m": 100.0,
                    "gimbal_yaw_deg": 0.0,
                    "gimbal_pitch_deg": -90.0,
                    "gimbal_roll_deg": 0.0,
                    "focal_mm": 24.0,
                    "digital_zoom": 1.0,
                    "bottom_x": 1920.0,
                    "bottom_y": 1080.0,
                }
            ]
        )
        projected = project_ground_points(data, self.config).iloc[0]
        self.assertTrue(projected["projection_valid"])
        self.assertAlmostEqual(projected["ground_east_m_raw"], 0.0, places=6)
        self.assertAlmostEqual(projected["ground_north_m_raw"], 0.0, places=6)

    def test_nadir_one_focal_length_right_projects_one_altitude_east(self) -> None:
        focal_pixels = self.config.frame_width * 24.0 / self.config.sensor_width_35mm
        data = pd.DataFrame(
            [
                {
                    "latitude": 18.5,
                    "longitude": 73.7,
                    "relative_altitude_m": 100.0,
                    "gimbal_yaw_deg": 0.0,
                    "gimbal_pitch_deg": -90.0,
                    "gimbal_roll_deg": 0.0,
                    "focal_mm": 24.0,
                    "digital_zoom": 1.0,
                    "bottom_x": 1920.0 + focal_pixels,
                    "bottom_y": 1080.0,
                }
            ]
        )
        projected = project_ground_points(data, self.config).iloc[0]
        self.assertAlmostEqual(projected["ground_east_m_raw"], 100.0, places=5)
        self.assertAlmostEqual(projected["ground_north_m_raw"], 0.0, places=5)

    def test_linear_motion_produces_metric_speed(self) -> None:
        time = np.arange(20, dtype=float) * 0.2
        segment = pd.DataFrame(
            {
                "time_seconds": time,
                "ground_east_m_raw": time * 2.0,
                "ground_north_m_raw": np.zeros_like(time),
            }
        )
        result = smooth_segment(segment, self.config)
        self.assertTrue(result["kinematics_valid"].all())
        self.assertAlmostEqual(result["speed_kmh"].median(), 7.2, places=2)
        self.assertAlmostEqual(result["acceleration_mps2"].median(), 0.0, places=2)

    def test_parse_dji_subtitle_fields(self) -> None:
        content = """1
00:00:01,000 --> 00:00:01,033
FrameCnt: 30 2026-08-21 17:40:51.577
[focal_len: 24.00] [dzoom_ratio: 1.00], [latitude: 18.566225] [longitude: 73.771845] [rel_alt: 70.473 abs_alt: 607.274] [gb_yaw: -126.2 gb_pitch: -63.1 gb_roll: 0.0]
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.srt"
            path.write_text(content, encoding="utf-8")
            telemetry = parse_telemetry(path, self.config)
        self.assertEqual(len(telemetry), 1)
        self.assertAlmostEqual(telemetry.iloc[0]["time_seconds"], 1.0)
        self.assertAlmostEqual(telemetry.iloc[0]["relative_altitude_m"], 70.473)
        self.assertAlmostEqual(telemetry.iloc[0]["gimbal_pitch_deg"], -63.1)

    def test_stabilization_homography_maps_ground_point(self) -> None:
        tracks = pd.DataFrame(
            {
                "source_frame": [100, 101],
                "bottom_x": [20.0, 20.0],
                "bottom_y": [30.0, 30.0],
            }
        )
        translated = np.array(
            [[101, 1, 0, 10, 0, 1, -5, 0, 0, 1]], dtype=float
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transforms.txt"
            np.savetxt(path, translated, delimiter=",")
            stabilized, reference_frame = stabilize_track_points(tracks, path)

        self.assertEqual(reference_frame, 100)
        self.assertAlmostEqual(stabilized.iloc[0]["projection_x"], 20.0)
        self.assertAlmostEqual(stabilized.iloc[1]["projection_x"], 30.0)
        self.assertAlmostEqual(stabilized.iloc[1]["projection_y"], 25.0)


if __name__ == "__main__":
    unittest.main()
