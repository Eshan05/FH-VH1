"""End-to-end join and media checks using a small, private-data-free capture."""

import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import cv2
import numpy as np

from video_intelligence import l4_dashboard, pipeline
from video_intelligence.replay import replay_media
from video_intelligence.shared.level_config import L4Config
from video_intelligence.shared.level_inputs import digest
from video_intelligence.replay.replay_crops import with_crops
from video_intelligence.tracking.tiled import Capture


def make_run(root, moving=True):
    recording = L4Config.load().recording
    alignment, detections, native = [], [], []
    for tick in range(24):
        f = tick * recording.stride
        alignment.append([f, 500, 0.2, *np.eye(3).ravel()])
        x = 1300 + (tick * 60 if moving else 0)
        for track_id, left in [(11, x), (35, 500)]:
            if track_id == 35 and tick > 1:
                continue
            box = [f, left, 1050, left + 80, 1120, 0.94, 0]
            native.append([*box, track_id, len(detections)])
            detections.append(box)

    capture = Capture(
        recording,
        ["car"],
        {"source": "synthetic"},
        np.asarray(alignment),
        np.asarray(detections),
        np.asarray(native),
    )
    srt = root / "poses.srt"
    times = [f"00:00:{i // 5:02d},{i % 5 * 200:03d}" for i in range(24)]
    times.append("00:05:30,000")
    srt.write_text(
        "".join(
            f"{n}\n{time} --> {time}\n"
            "[focal_len: 24] [dzoom_ratio: 1] [latitude: 18.5] [longitude: 73.7] "
            "[rel_alt: 100] gb_yaw: 0 gb_pitch: -90 gb_roll: 0\n\n"
            for n, time in enumerate(times, 1)
        )
    )
    run = root / "run"
    pipeline.run(capture, srt, run, tracking="fasttrack")
    return run


class NetworkDashboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_shared_observations_not_track_fragments_drive_inspection(self):
        run = make_run(self.root)
        data = l4_dashboard.evidence(run)
        (trip,) = data["events"]
        self.assertEqual(trip["trackId"], 11)
        self.assertEqual(sum(len(t["context"]) for t in data["frameSeries"]), 2)
        self.assertEqual([s["index"] for s in trip["samples"]], list(range(24)))
        self.assertEqual(trip["samples"][3]["box"], [1480, 1050, 1560, 1120])
        self.assertEqual(
            data["frameSeries"][trip["completion"]]["sourceFrame"],
            (trip["completionFrame"] - 1) * 6,
        )
        # Same dimensions and run directory are not proof of common provenance.
        with (run / "l3/movement_events.csv").open("a") as fp:
            fp.write("\n")
        with self.assertRaisesRegex(ValueError, "Stale analysis"):
            l4_dashboard.evidence(run)

    def test_partial_or_reused_id_cannot_turn_into_a_map_journey(self):
        props = {"id": 4, "source": "one", "target": "two", "first": 12, "last": 24}
        points = np.array([[1, 2], [3, 4], [5, 6]], float)
        samples = [
            {"index": i, "point": p, "piece": 3, "arm": a, "direction": d}
            for i, (p, a, d) in enumerate(
                zip(
                    points,
                    ["one", "junction", "two"],
                    ["in", "unknown", "out"],
                    strict=True,
                )
            )
        ]
        event = {"trackId": 4, "samples": samples, "journey": None}
        data = {
            "frameSeries": [{"sourceFrame": i} for i in (12, 18, 24)],
            "events": [event],
        }
        l4_dashboard.link_journeys(data, [(dict(props, first=6, last=18), points)], 6)
        self.assertIsNone(event["journey"])
        with self.assertRaisesRegex(ValueError, "Inconsistent mapped path"):
            l4_dashboard.link_journeys(data, [(props, points + 1)], 6)
        samples[2]["piece"] = 4
        with self.assertRaisesRegex(ValueError, "Inconsistent mapped path"):
            l4_dashboard.link_journeys(data, [(props, points)], 6)
        samples[2]["piece"] = 3
        l4_dashboard.link_journeys(data, [(props, points)], 6)
        self.assertEqual(event["journey"], {"origin": "one", "destination": "two"})

    def test_registration_checks_the_box_centre_not_the_bottom_edge(self):
        event = {"samples": [{"index": 1, "box": [12, 4, 14, 10], "point": [5, 7]}]}
        poses = np.stack([np.eye(3), np.eye(3)])
        poses[1, 0, 2] = -8
        data = {"events": [event]}
        self.assertEqual(replay_media.check_projection(data, np.eye(3), poses), 0)
        with self.assertRaisesRegex(ValueError, "registered map"):
            replay_media.check_projection(data, np.eye(3), poses[::-1])

    def test_colour_votes_are_linked_to_the_native_samples(self):
        data = l4_dashboard.evidence(make_run(self.root))
        native = np.full((2160, 3840, 3), (0, 0, 250), np.uint8)
        with redirect_stdout(StringIO()):
            frames = with_crops(iter([native] * 24), data, self.root)
            self.assertEqual(sum(1 for _ in frames), 24)
        result = data["events"][0]["colour"]
        self.assertEqual(result["vote"], "red")
        self.assertEqual(len(result["crops"]), 3)
        for crop in result["crops"]:
            frame = data["frameSeries"][crop["index"]]["sourceFrame"]
            path = self.root / crop["file"]
            self.assertEqual(path.stem, f"11-{frame}")
            self.assertTrue(path.is_file())

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_relocatable_bundle_and_a_broken_frame_cache(self):
        run = make_run(self.root, moving=False)
        images = self.root / "frames"
        images.mkdir()
        hashes = self.root / "hashes.json"
        raw = np.full((900, 1600, 3), (20, 50, 200), np.uint8)
        index = {}
        for frame in range(0, 24 * 6, 6):
            jpg = images / f"{frame}.jpg"
            cv2.imwrite(str(jpg), raw)
            index[frame] = digest(jpg)
        hashes.write_text(json.dumps(index))
        dest = self.root / "web"
        report = l4_dashboard.build(run, dest, frames=images, hashes=hashes)
        self.assertEqual(report["movements"], 0)
        relocated = self.root / "copied"
        dest.rename(relocated)
        for item, expected in report["sha256"].items():
            self.assertEqual(digest(relocated / item), expected)
        movie = cv2.VideoCapture(str(relocated / "replay.mp4"))
        try:
            self.assertEqual(movie.get(cv2.CAP_PROP_FRAME_COUNT), 24)
            ok, frame = movie.read()
            self.assertTrue(ok)
            self.assertGreater(frame[-100, 900, 2], 180)
        finally:
            movie.release()
        with self.assertRaises(FileExistsError):
            l4_dashboard.build(run, relocated, frames=images, hashes=hashes)
        index[0] = "stale"
        hashes.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "Wrong source image"):
            l4_dashboard.build(run, dest, frames=images, hashes=hashes)
        self.assertFalse(dest.exists())
