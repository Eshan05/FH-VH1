"""Audit the shared pipeline's exported evidence, without rerunning a tracker."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from video_intelligence.shared.level_inputs import digest

# The analysis JSON and queue trace gained fields; compare the original products.
CORE_PRODUCTS = (
    "tracks.csv",
    "kinematics.csv",
    "l3/movement_events.csv",
    "l3/frame_metrics.csv",
    "l4/bindings.csv",
)
PRODUCTS = CORE_PRODUCTS + (
    "l4/queues.geojson",
    "l4/movements.geojson",
    "l4/band_metrics.csv",
    "l4/direction_changes.csv",
)


def check_window(run: Path, baseline: Path | None) -> Counter:
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    for name in (
        *CORE_PRODUCTS,
        "capture.npz",
        "transforms.txt",
        "l3/l3_analysis.json",
        "l4/queue_decisions.csv",
    ):
        if digest(run / name) != manifest["sha256"][name]:
            raise ValueError(f"Stale or modified export: {run / name}")
    if baseline:
        for name in PRODUCTS:
            if digest(run / name) != digest(baseline / name):
                raise ValueError(f"Different from baseline: {run / name}")

    kin = pd.read_csv(run / "kinematics.csv").set_index(["source_frame", "track_id"])
    bindings = pd.read_csv(run / "l4/bindings.csv", keep_default_na=False)
    trace = pd.read_csv(run / "l4/queue_decisions.csv", keep_default_na=False)
    keys = ["frame", "id", "queue"]
    pd.testing.assert_frame_equal(bindings[keys], trace[keys])
    trace = trace.set_index(keys[:2])
    if (
        len(kin) != manifest["observations"]
        or not kin.index.is_unique
        or not kin.index.sort_values().equals(trace.index.sort_values())
    ):
        raise ValueError(f"Incomplete queue decisions: {run}")

    data = json.loads((run / "l3/l3_analysis.json").read_text(encoding="utf-8"))["data"]
    events = data["events"]
    ledger = pd.read_csv(run / "l3/movement_events.csv")
    if (
        len(events) != manifest["movements"]
        or [e["trackId"] for e in events] != ledger.track_id.tolist()
    ):
        raise ValueError(f"Movement set differs from the ledger: {run}")
    counts = Counter(
        windows=1,
        compared=len(PRODUCTS) if baseline else 0,
        observations=len(kin),
        queued=int(trace.queue.ne("").sum()),
        movements=len(events),
        simultaneous_ticks=int(ledger.completion_frame.value_counts().gt(1).sum()),
        inspected=0,
        inspected_queued=0,
    )
    for event, movement in zip(events, ledger.itertuples(), strict=True):
        indices = [s["index"] for s in event["samples"]]
        if (
            not indices
            or indices != sorted(set(indices))
            or indices[0] < 0
            or indices[-1] >= len(data["frameSeries"])
            or len(indices) != movement.observations
            or event["observations"] != movement.observations
            or event["completionFrame"] != movement.completion_frame
        ):
            raise ValueError(f"Incorrect path for ID {movement.track_id}: {run}")
        completion = []
        for sample in event["samples"]:
            tick = data["frameSeries"][sample["index"]]
            key = tick["sourceFrame"], movement.track_id
            row, decision = kin.loc[key], trace.loc[key]
            # Half a unit in the last exported place, plus CSV round-off.
            if not (
                row.kinematics_valid
                and row.processed_frame == tick["processedFrame"]
                and abs(row.bottom_x - sample["x"]) <= 0.05000001
                and abs(row.bottom_y - sample["y"]) <= 0.05000001
                and abs(row.time_seconds - tick["sourceTime"]) <= 0.00050001
                and abs(row.speed_kmh - sample["speedKmh"]) <= 0.00500001
                and sample["detector"] == row.detector_class_name
                and sample["tracker"] == row.class_name
                and sample["display"] == row.display_class
                and sample["basis"] == row.display_basis
                and sample["queue"]
                == {
                    "region": decision.queue,
                    "arrival": decision.arrival,
                    "extension": decision.extension,
                }
            ):
                raise ValueError(f"Incorrect evidence at frame/ID {key}: {run}")
            if tick["processedFrame"] == movement.completion_frame:
                completion.append(tick["sourceTime"])
            counts["inspected"] += 1
            counts["inspected_queued"] += bool(decision.queue)
        if completion != [event["completionTimeSeconds"]]:
            raise ValueError(f"Incorrect replay time for ID {movement.track_id}: {run}")
    return counts


def check(root: Path, baseline: Path | None = None) -> Counter:
    def windows(path):
        return {m.parent.name for m in path.glob("*/run.json")}

    names = windows(root)
    if baseline and baseline.resolve() == root.resolve():
        raise ValueError("Choose a separate baseline")
    if not names or (baseline and names != windows(baseline)):
        raise ValueError(f"Empty or mismatched window sets: {root}")
    totals = Counter()
    for name in sorted(names):
        totals.update(check_window(root / name, baseline / name if baseline else None))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory of shared pipeline runs")
    parser.add_argument(
        "--baseline", type=Path, help="Earlier runs with the same window names"
    )
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.baseline), indent=2))
