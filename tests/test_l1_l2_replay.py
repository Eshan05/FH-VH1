import io
import runpy
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parents[1] / ".experiments/l1-l2"
replay = runpy.run_path(str(HERE / "replay.py"))
audit = runpy.run_path(str(HERE / "audit.py"))


class RecoveredStudies(unittest.TestCase):
    def setUp(self):
        self.jobs = replay["catalogue"]()
        self.inputs = {
            k: "folder with spaces/" + k
            for k in ("intersection", "multi", "geo", "osm", "satellite", "audit")
        }
        self.root = Path("test output")

    def test_all_dependencies_resolve_and_l1_accepts_historical_options(self):
        from video_intelligence.l1 import build_parser, validate_args

        parser = build_parser()
        steps = replay["plan"](self.jobs, self.jobs, self.root, self.inputs)
        self.assertEqual(set(steps), set(self.jobs))
        for name, cmd in steps.items():
            with self.subTest(name=name):
                self.assertFalse(any("@" in token for token in cmd))
                if cmd[1] == "main.py":
                    args = parser.parse_args(cmd[2:])
                    validate_args(parser, args)
                    self.assertEqual(Path(args.output_dir), self.root / name)
                    self.assertIn(
                        args.video, (self.inputs["intersection"], self.inputs["multi"])
                    )
        for tracker in (
            "bytetrack",
            "fasttrack",
            "ocsort",
            "tracktrack",
            "botsort",
            "deepocsort",
        ):
            args = parser.parse_args(steps["yolo-" + tracker][2:])
            self.assertEqual(
                (args.model, args.tracker, args.duration, args.stride),
                ("yolo26s.pt", tracker, 3, 6),
            )

    def test_comparison_shares_detections_not_transforms(self):
        steps = replay["plan"](self.jobs, ["compare"], self.root, self.inputs)
        self.assertEqual(sum(cmd[1] == "main.py" for cmd in steps.values()), 1)
        self.assertEqual(steps["intersection-baseline"][3:5], steps["stabilized"][3:5])
        self.assertNotIn("--stabilization-transforms", steps["intersection-baseline"])
        self.assertLess(
            list(steps).index("geo-transforms"), list(steps).index("stabilized")
        )
        self.assertEqual(list(steps)[-1], "compare")

    def test_comparison_rejects_changed_detection_even_with_same_id(self):
        rows = pd.DataFrame([{k: 1 for k in audit["IDENTITY"]}])
        altered = rows.copy()
        altered["x1"] = 2
        with (
            patch.object(pd, "read_csv", side_effect=[rows, altered]),
            self.assertRaises(AssertionError),
        ):
            audit["compare"](Path("a"), Path("b"))

    def test_dry_run_does_not_launch_children(self):
        with (
            patch("sys.argv", ["replay.py", "compare"]),
            patch("subprocess.run") as run,
            redirect_stdout(io.StringIO()),
        ):
            replay["main"]()
            run.assert_not_called()
