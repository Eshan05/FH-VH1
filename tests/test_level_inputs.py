import json
import tempfile
import unittest
from pathlib import Path

from video_intelligence.l3 import analyze
from video_intelligence.shared.level_inputs import kinematics, registered


class InputTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.csv = self.root / "tracks.csv"
        self.csv.write_text(
            "video,source_frame,track_id,class_name,center_x,center_y\n"
            "Intersection_Merged.MP4,9890,7,car,30,60\n"
            "Intersection_Merged.MP4,9902,7,car,33,63\n"
        )

    def test_registration_preserves_missing_tick(self):
        h = self.root / "h.txt"
        h.write_text("9902,1,0,3,0,1,-3,0,0,1\n")
        self.assertEqual(
            registered(self.csv, h),
            [(9890, [[7, "car", 10, 20]]), (9896, []), (9902, [[7, "car", 12, 20]])],
        )

    def test_no_implicit_camera_fallback(self):
        (self.root / "kinematics_summary.json").write_text(
            json.dumps({"stabilization": {"reference_source_frame": 0}})
        )
        with self.assertRaisesRegex(ValueError, "calibration"):
            registered(self.csv)

    def test_invalid_tracks(self):
        p = self.root / "input.jsonl"
        for value in (
            '[0,[[1,"car",0,0],[1,"car",1,1]]]',
            '[0,[[1,"car",0,0]]]\n[7,[]]',
            '[0,[[1,"car",NaN,0]]]',
        ):
            p.write_text(value)
            with self.assertRaises(ValueError):
                registered(p)

    def test_analysis_without_media(self):
        self.csv.write_text(
            "source_frame,processed_frame,time_seconds,track_id,class_name,bottom_x,bottom_y,speed_kmh,kinematics_valid\n"
            + "".join(
                f"{6 * i},{i + 1},{i / 5},1,car,{1350 + i * 100},1120,12,True\n"
                for i in range(15)
            )
        )
        result = analyze(kinematics(self.csv), "endpoint")
        self.assertEqual(len(result.crossings), 1)
        stats = result.metrics().to_dict("records")
        self.assertEqual(stats[0]["completed_movements"], 0)
        self.assertEqual(stats[-1]["completed_movements"], 1)
        self.assertEqual(stats[-1]["moving_motor_vehicles"], 1)

    def test_csv_chunks_never_split_a_frame_or_hide_a_duplicate(self):
        h = self.root / "h.txt"
        h.write_text("9896,1,0,0,0,1,0,0,0,1\n")
        with self.csv.open("w") as fp:
            fp.write("video,source_frame,track_id,class_name,center_x,center_y\n")
            for i in range(8193):
                fp.write(f"Intersection_Merged.MP4,9896,{i},car,30,60\n")
        (frame,) = registered(self.csv, h)
        self.assertEqual(len(frame[1]), 8193)
        with self.csv.open("a") as fp:
            fp.write("Intersection_Merged.MP4,9896,1,car,60,90\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            registered(self.csv, h)
