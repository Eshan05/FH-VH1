import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from scripts.package_levels import package, shared_inputs
from video_intelligence.l3_dashboard import ASSETS
from video_intelligence.l4_dashboard import ASSETS as NETWORK_ASSETS
from video_intelligence.shared.level_config import DEFAULT_PROFILE


class ArchiveTests(unittest.TestCase):
    def test_source_archive_contains_runtime_and_templates_not_recordings(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "levels.zip"
            package(output)
            with ZipFile(output) as archive:
                hashes = json.loads(archive.read("replay-manifest.json"))
                for module in (
                    "tracking/tiled",
                    "analysis/queue_methods",
                    "replay/replay_media",
                    "shared/level_config",
                ):
                    self.assertIn(f"video_intelligence/{module}.py", hashes)
                for runner in ("measure", "tiles", "multi_trt", "reuse", "check_reuse"):
                    self.assertIn(f".experiments/pybench/{runner}.py", hashes)
                self.assertIn(".experiments/ednet-tensorrt-cpp/benchmark.py", hashes)
                self.assertFalse(any(name.startswith("artifacts/") for name in hashes))
                self.assertEqual(
                    set(archive.namelist()), set(hashes) | {"replay-manifest.json"}
                )
                for name, expected in hashes.items():
                    self.assertEqual(
                        sha256(archive.read(name)).hexdigest(), expected, name
                    )
                for asset in ASSETS:
                    self.assertIn(f"dashboard/l3/{asset}", hashes)
                for asset in (*NETWORK_ASSETS, "index.html", "icons.svg", "tsconfig.json"):
                    self.assertIn(f"dashboard/l4/{asset}", hashes)
                    if asset.endswith(".js"):
                        self.assertIn(f"dashboard/l4/{asset[:-3]}.ts", hashes)
                self.assertIn("scripts/extract_track_crops.py", hashes)
                self.assertIn("scripts/classify_track_colors.py", hashes)
                self.assertIn("scripts/check_network_dashboard.mjs", hashes)
                self.assertIn("scripts/check_level_dashboard.mjs", hashes)
                self.assertIn("scripts/check_level_replay.py", hashes)
                self.assertIn("docs/movement_replay.md", hashes)
                self.assertFalse(set(hashes) & {p.as_posix() for p in shared_inputs()})
                profile = json.loads(
                    archive.read("video_intelligence/" + DEFAULT_PROFILE.name)
                )
                self.assertIn("video_intelligence/" + profile["geometry"], hashes)
                self.assertTrue(
                    all(
                        not name.startswith(("dataset/", "artifacts/"))
                        for name in hashes
                    )
                )
                self.assertFalse(
                    any(
                        name.endswith(
                            (".engine", ".mp4", ".jsonl", ".srt", ".npz", ".npy")
                        )
                        for name in hashes
                    )
                )
            with self.assertRaises(FileExistsError):
                package(output)
