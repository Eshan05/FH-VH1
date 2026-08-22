"""Build deterministic source, analysis replay or private GPU archives."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "": "README.md pyproject.toml uv.lock",
    "scripts": (
        "package_levels.py raw_intersection.py visual_queue_check.py compare_levels.py "
        "render_l3_demo.py build_l3_dashboard_data.py replay_l3.ps1 "
        "check_level_dashboard.mjs check_level_replay.py check_network_dashboard.mjs "
        "classify_track_colors.py extract_track_crops.py record_network_dashboard.mjs"
    ),
    "dashboard/l3": "index.html app.js app.ts styles.css tsconfig.json",
    "dashboard/l4": (
        "index.html icons.svg styles.css tsconfig.json model.ts model.js "
        "scene.ts scene.js panels.ts panels.js app.ts app.js"
    ),
    "docs": "level_methods.md movement_replay.md network_replay.md l3_approach.md l4_quest.md",
    "configs": "l1_rois.json raw_intersection.json l4_boundary.json l4_visual_review.json l3_visual_review.json l3_baner_visible.json",
    ".experiments/ednet-tensorrt-cpp": "common.py benchmark.py export_onnx.py build_engine.py README.md",
    ".experiments/spatial-grounding": "motion_rule.py gap_join.py",
    ".experiments/spatial-grounding/accuracy": (
        "score.py collect.py reference.py blind.py extension.py "
        "shared_tracking.py review_shared.py shared.md "
        "rickshaw_study.py review_rickshaws.py rickshaw.md "
        "rickshaw_marks.json rickshaw_fresh.json rickshaw_mixed.json"
    ),
}


def source_paths():
    paths = {
        Path(folder) / name for folder, names in FILES.items() for name in names.split()
    }
    # Package code by ownership, not by a second list of every imported module.
    package = ROOT / "video_intelligence"
    paths.update(
        p.relative_to(ROOT)
        for p in package.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    paths.update(p.relative_to(ROOT) for p in (ROOT / "tests").glob("test_level*.py"))
    profile = package / "baner.json"
    geometry = package / json.loads(profile.read_text(encoding="utf-8"))["geometry"]
    if not geometry.resolve().is_relative_to(package) or geometry.suffix != ".json":
        raise ValueError("The shipped profile must use package-local geometry")
    paths.update((profile.relative_to(ROOT), geometry.resolve().relative_to(ROOT)))
    for sub in [
        "pybench",
        "tracking",
        "tracking/sort",
        "tracking/merge",
        "tracking/gap-audit",
        "tracking/visual",
        "spatial-grounding/calibration",
        "spatial-grounding/transfer-oblique",
    ]:
        folder = ROOT / ".experiments" / sub
        paths.update(
            p.relative_to(ROOT)
            for p in folder.glob("*")
            if p.suffix in {".py", ".md"} and p.is_file()
        )
    return paths


def shared_inputs():
    """Private inputs for re-scoring the 12 tracking and three queue windows."""
    study = Path(".experiments/spatial-grounding")
    accuracy = study / "accuracy"
    vendor = accuracy / "vendor"
    paths = {
        Path("artifacts/l3/verified/intersection.srt"),
        study / "baner.osm",
        study / "class-flow/traffic.geojson",
        study / "calibration/road-fit.geojson",
        accuracy / "expanded/tracking.csv",
        accuracy / "expanded/l4-tracking.csv",
        accuracy / "run/tracks.csv",
        vendor / "trackeval-1.3.0.dist-info/licenses/LICENSE",
        vendor / "trackeval-1.3.0.dist-info/METADATA",
        vendor / "trackeval/__init__.py",
    }
    paths.update(
        p.relative_to(ROOT) for p in (ROOT / vendor / "trackeval").rglob("*.py")
    )
    # Frozen study selection, not a wildcard over unrelated detector caches.
    # Matches collect.clips (except calibration overlap) and rickshaw_study.WINDOWS.
    for clip in (130, 275, 322):
        paths.add(accuracy / f"run/input-{clip}.csv")
    windows = {
        "accuracy/run": [(3906, 23), (8242, 120), (9660, 38)],
        "junction-flow/return-check": [(42, 25), (354, 25), (2116, 25)],
        "junction-flow/time-check": [(3297, 31), (7505, 25)],
        "junction-flow/outbound-check": [(7019, 25)],
    }
    for folder, selections in windows.items():
        path = study / folder
        paths.add(path / "alignment.csv")
        for first, count in selections:
            paths.update(path / f"{first + tick * 6}.npy" for tick in range(count))
    for window in ("review-5490", "review-9672", "queue-east", "late-4k"):
        paths.add(Path("artifacts/tracking-parity/integrated") / window / "capture.npz")
    for window in ("fresh-control", "mixed-control"):
        paths.add(Path("artifacts/tricycle-study") / window / "capture.npz")
    return paths


def package(output, replay=False, gpu=False, shared_replay=False):
    paths = source_paths()
    if shared_replay:
        paths.update(shared_inputs())
    if gpu:
        runtime = Path(".experiments/ednet-tensorrt-cpp")
        paths.add(runtime / "models/ednet-medium-1280-fp32.engine")
    if replay or gpu:
        image_root = Path(".experiments/spatial-grounding/transfer-oblique/junction")
        for sample in json.loads((ROOT / "configs/l4_visual_review.json").read_text())[
            "frames"
        ]:
            paths.update(
                image_root / f"{sample['frame'] - offset}.jpg" for offset in (60, 0)
            )
        paths.add(
            Path(".experiments/spatial-grounding/transfer-oblique/junction_full.jsonl")
        )
        for clip in ["pulse120", "pulse330"]:
            folder = Path("artifacts/l3/verified") / clip
            paths.update(
                folder / name for name in ("kinematics.csv", "kinematics_summary.json")
            )
        paths.add(
            Path(
                "dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt"
            )
        )
    hashes = {}
    for path in paths:
        if (
            path.is_absolute()
            or ".." in path.parts
            or not (ROOT / path).is_file()
            or not (ROOT / path).resolve().is_relative_to(ROOT)
        ):
            raise ValueError(path)
    with ZipFile(output, "x") as archive:
        for path in sorted(paths):
            data = (ROOT / path).read_bytes()
            hashes[path.as_posix()] = sha256(data).hexdigest()
            archive.writestr(ZipInfo(path.as_posix()), data, compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo("replay-manifest.json"), json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--shared-replay",
        action="store_true",
        help="Private labelled-window replay with local detections, telemetry and TrackEval; no footage",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Local private replay with the trusted machine-specific engine; supply footage and TensorRT separately",
    )
    args = parser.parse_args()
    package(args.output, args.replay, args.gpu, args.shared_replay)
