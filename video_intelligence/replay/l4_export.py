"""CSV and GeoJSON serializers for the network analysis."""

import csv
import json
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..analysis.l4_analysis import Change, Journey, NetworkAnalysis, NetworkFrame, Sample
from ..shared.road_geometry import RoadGeometry


def feature(geometry: RoadGeometry, role: str, points, **props):
    p = geometry.ll(points).tolist()
    return {
        "type": "Feature",
        "properties": dict(role=role, **props),
        "geometry": {
            "type": "LineString" if len(p) > 1 else "Point",
            "coordinates": p if len(p) > 1 else p[0],
        },
    }


def write(dest: Path, name: str, features: Iterable[dict]):
    with (dest / name).open("w", encoding="utf-8") as stream:
        stream.write(
            '{"type":"FeatureCollection","attribution":"OpenStreetMap contributors, ODbL; estimated road geometry","features":['
        )
        for j, item in enumerate(features):
            if j:
                stream.write(",")
            stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")))
        stream.write("]}")


def road_features(geometry: RoadGeometry):
    for key, p in geometry.regions.items():
        yield feature(geometry, "corridor", geometry.en(np.vstack([p, p[0]])), arm=key)
    for band in geometry.bands:
        yield feature(geometry, "estimated_band", band.axis, band=band.key)


@contextmanager
def table(path: Path, columns):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(columns)
        yield writer


def frame_features(dest: Path, geometry: RoadGeometry, frames: Iterable[NetworkFrame]):
    with (
        table(dest / "bindings.csv", Sample._fields) as samples,
        table(dest / "direction_changes.csv", Change._fields) as changes,
        table(
            dest / "queue_decisions.csv",
            ("frame", "id", "queue", "arrival", "extension"),
        ) as decisions,
    ):
        for frame in frames:
            samples.writerows(frame.samples)
            changes.writerows(frame.changes)
            decisions.writerows(
                (s.frame, s.id, s.queue, *frame.reasons[s.id]) for s in frame.samples
            )
            for span in frame.spans:
                yield feature(
                    geometry,
                    "observed_center_span",
                    span.line,
                    frame=span.frame,
                    arm=span.arm,
                    ids=span.ids,
                    estimated_m=span.estimated_m,
                )


def journey_features(geometry: RoadGeometry, journeys: Iterable[Journey]):
    for j in journeys:
        yield feature(
            geometry,
            "observed_desire_line",
            j.points,
            id=j.id,
            source=j.source,
            target=j.target,
            first=j.first,
            last=j.last,
        )


def export(
    dest: Path, analysis: NetworkAnalysis, frames: Iterable[NetworkFrame], method: str
):
    geometry = analysis.geometry
    write(dest, "geometry.geojson", road_features(geometry))
    write(dest, "queues.geojson", frame_features(dest, geometry, frames))
    write(dest, "movements.geojson", journey_features(geometry, analysis.finish()))
    columns = (
        "band",
        "observed_ids",
        "samples",
        "queued_samples",
        "speed_samples",
        "median_estimated_kmh",
    )
    with table(dest / "band_metrics.csv", columns) as writer:
        for key, b in sorted(analysis.bands.items()):
            writer.writerow(
                (
                    key,
                    len(b.ids),
                    b.samples,
                    b.queued,
                    len(b.speeds),
                    np.median(b.speeds) if b.speeds else None,
                )
            )
    summary = analysis.summary(method)
    (dest / "l4_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
