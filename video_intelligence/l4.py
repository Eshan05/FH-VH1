"""Map a stream of registered tracks to a calibrated road network."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .analysis.l4_analysis import NetworkAnalysis, SpeedWindow
from .replay.l4_export import export
from .shared.level_config import DEFAULT_PROFILE, L4Config
from .shared.level_inputs import registered_samples
from .analysis.queue_methods import DEFAULT_QUEUE, QUEUE_METHODS
from .shared.road_geometry import RoadGeometry


def band_speed(df: pd.DataFrame, config: L4Config | None = None) -> pd.Series:
    """Batch adapter for pre-segmented observations in existing studies."""
    recording = (config or L4Config.load()).recording
    windows = {}
    speeds = []
    for row in df.itertuples(index=False):
        key = (row.id, row.piece)
        if key not in windows:
            windows[key] = SpeedWindow()
        speeds.append(windows[key].observe(recording, row.band, row.east, row.north))
    return pd.Series(speeds, index=df.index, dtype=float)


def run(
    source: Path,
    dest: Path,
    method: str = DEFAULT_QUEUE,
    transforms: Path | None = None,
    config: L4Config | None = None,
):
    if dest.exists():
        raise FileExistsError(dest)
    config = config or L4Config.load()
    geometry = RoadGeometry(config)
    analysis = NetworkAnalysis(geometry, QUEUE_METHODS[method].start(geometry))
    samples = registered_samples(source, transforms, config)
    dest.parent.mkdir(exist_ok=True, parents=True)
    # Parsing is lazy; publish only when even the last input row passed validation.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        frames = (analysis.step(sample.frame, sample.speeds) for sample in samples)
        summary = export(staging, analysis, frames, method)
        staging.rename(dest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tracks", type=Path, help="Registered JSONL, L2 CSV or L1 CSV with --transforms"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=tuple(QUEUE_METHODS), default=DEFAULT_QUEUE)
    parser.add_argument(
        "--transforms", type=Path, help="Full-size frame-to-reference homographies"
    )
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.tracks,
                args.output_dir,
                args.method,
                args.transforms,
                L4Config.load(args.profile),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
