"""L3 command line and result files."""

import argparse
import json
from pathlib import Path

from .analysis.l3_analysis import L3Result, analyze, summary
from .shared.level_config import DEFAULT_PROFILE, L3Config
from .shared.level_inputs import digest, kinematics
from .analysis.movements import DEFAULT_MOVEMENT, MOVEMENT_METHODS


def export(
    result: L3Result,
    source: Path,
    dest: Path,
    *,
    observations=None,
    queues: tuple[str, Path] | None = None,
):
    from .l3_dashboard import dashboard_data

    ledger = dest / "movement_events.csv"
    frames = dest / "frame_metrics.csv"
    result.ledger().to_csv(ledger, index=False)
    result.metrics().to_csv(frames, index=False)
    report = summary(result)
    (dest / "l3_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    # Bind the dashboard handoff to the exact inputs used by the compatibility CLI.
    bundle = {
        "sha256": [digest(p) for p in (source, ledger, frames)],
        "data": dashboard_data(result, observations, queues),
    }
    (dest / "l3_analysis.json").write_text(
        json.dumps(bundle, allow_nan=False), encoding="utf-8"
    )
    return report


def render(args: argparse.Namespace):
    dest = args.output.parent if args.output else args.output_dir
    config = L3Config.load(getattr(args, "profile", DEFAULT_PROFILE))
    data = kinematics(args.kinematics, config.recording)
    result = analyze(data, args.method, config)
    dest.mkdir(parents=True, exist_ok=bool(args.output))
    if args.output:
        from .replay.l3_video import render_video

        render_video(args, data, result)
    report = export(result, args.kinematics, dest, observations=data)
    print(json.dumps(report, indent=2))
    print(dest.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze L2 kinematics with optional video replay."
    )
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("kinematics", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--output-dir", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument(
        "--fps", type=float, help="Playback rate, defaults to the nominal sample rate"
    )
    parser.add_argument("--max-detail-tracks", type=int, default=24)
    parser.add_argument(
        "--method", choices=tuple(MOVEMENT_METHODS), default=DEFAULT_MOVEMENT
    )
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    if bool(args.video) != bool(args.output):
        parser.error("Use video with --output or kinematics alone with --output-dir")
    if (
        args.width < 2
        or args.width % 2
        or (args.fps is not None and not 0 < args.fps < float("inf"))
    ):
        parser.error("Use an even positive output width and a positive playback rate")
    render(args)


if __name__ == "__main__":
    main()
