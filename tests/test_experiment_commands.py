"""Check the study index without opening recordings or running inference."""

import ast
import io
import re
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / ".experiments/spatial-grounding"


class ExperimentCommands(unittest.TestCase):
    def test_calibration_studies_have_distinct_documented_entry_points(self):
        folder = ROOT / "calibration"
        index = (folder / "README.md").read_text(encoding="utf-8")
        entries = re.findall(
            r"^\| \[.*?\]\(([^)]+\.py)\) \| (.+) \|$", index, re.MULTILINE
        )
        seen = set()
        for module, cell in entries:
            with self.subTest(module=module):
                tree = ast.parse((folder / module).read_bytes())
                functions = [
                    n.name for n in tree.body if isinstance(n, ast.FunctionDef)
                ]
                calls = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id == "dispatch"
                ]
                self.assertEqual(len(calls), 1)
                registry = calls[0].args[0]
                names = [key.value for key in registry.keys]
                self.assertEqual(names, re.findall(r"`(\w+)`", cell))
                for name, target in zip(names, registry.values, strict=True):
                    self.assertNotIn(name, seen)
                    seen.add(name)
                    self.assertEqual(target.id, "run_" + name)
                    self.assertEqual(functions.count(target.id), 1)
        self.assertGreaterEqual(len(seen), 98)

    def test_calibration_dispatch_forwards_study_options(self):
        dispatch = runpy.run_path(str(ROOT / "calibration/study_cli.py"))["dispatch"]
        with patch.object(sys, "argv", ["family.py", "example", "--limit", "2"]):
            with self.assertRaises(SystemExit):
                dispatch({"other": lambda: self.fail("wrong study ran")})
        with patch.object(sys, "argv", ["family.py", "example", "--limit", "2"]):
            received = []
            dispatch({"example": lambda: received.extend(sys.argv[1:])})
            self.assertEqual(received, ["--limit", "2"])

    def test_documented_studies_are_selectable(self):
        index = (ROOT / "README.md").read_text(encoding="utf-8")
        entries = re.findall(
            r"^\| \[.*?\]\(([^)]+\.py)\) \| (.+) \|$", index, re.MULTILINE
        )
        self.assertTrue(entries)
        for relative, cell in entries:
            with self.subTest(runner=relative):
                path = str(ROOT / relative)
                commands = set(re.findall(r"`(\w+)`", cell))
                namespace = runpy.run_path(path)
                self.assertEqual(
                    commands,
                    {name[4:] for name in namespace if name.startswith("run_")},
                )
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", [path, "--help"]),
                    redirect_stdout(output),
                    self.assertRaises(SystemExit) as result,
                ):
                    runpy.run_path(path, run_name="__main__")
                self.assertEqual(result.exception.code, 0)
                choices = re.search(r"\{([^}]+)\}", output.getvalue())
                self.assertIsNotNone(choices)
                self.assertEqual(commands, set(choices.group(1).split(",")))
