"""Frame-at-a-time network analytics. No file or presentation dependencies."""

from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..shared.level_config import Recording
from ..shared.level_inputs import Frame
from .queue_methods import QueueTracker, Reasons, explain
from ..shared.road_geometry import Position, RoadGeometry


class Sample(NamedTuple):
    frame: int
    id: int
    kind: str
    east: float
    north: float
    arm: str
    direction: str
    band: str
    queue: str
    lon: float
    lat: float
    approach: str
    piece: int
    estimated_kmh: float | None


class Change(NamedTuple):
    frame: int
    id: int
    spatial: str
    observed: str


class Span(NamedTuple):
    frame: int
    arm: str
    ids: list[int]
    estimated_m: float
    line: list[np.ndarray]


class Journey(NamedTuple):
    id: int
    source: str
    target: str
    first: int
    last: int
    points: list[np.ndarray]


@dataclass
class NetworkFrame:
    number: int
    samples: list[Sample] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    reasons: dict[int, Reasons] = field(default_factory=dict)


@dataclass
class SpeedWindow:
    band: str = "unresolved"
    points: deque = field(default_factory=deque)

    def observe(
        self, recording: Recording, band: str, east: float, north: float
    ) -> float | None:
        if band != self.band:
            self.points.clear()
            self.band = band
        if band == "unresolved":
            return None
        self.points.append((east, north))
        if len(self.points) <= recording.speed_ticks:
            return None
        x, y = self.points.popleft()
        return np.hypot(east - x, north - y) * 3.6 / recording.speed_seconds


@dataclass
class TrackPiece:
    """One ID with no missing ticks. Only an inbound start can become a journey."""

    first: int
    history: deque[Position] = field(default_factory=deque)
    speed: SpeedWindow = field(default_factory=SpeedWindow)
    points: list[np.ndarray] = field(default_factory=list)
    approach: str = ""
    entry: str = ""
    exit: str = ""
    crossed: bool = False
    through: bool = False

    def advance(self, position: Position, ground: np.ndarray):
        self.history.append(position)
        if position.direction == "in":
            self.approach = position.arm
        if not self.entry and position.direction != "unknown":
            if position.direction == "out":
                self.points.clear()
                self.entry = "outside"
            else:
                self.entry = position.arm
        if self.entry == "outside":
            return
        # A row view would pin every other vehicle in the projection batch.
        self.points.append(ground.copy())
        if position.arm == "junction" and self.entry:
            self.crossed = True
        if position.direction != "unknown":
            self.exit = position.arm if position.direction == "out" else ""
            self.through = self.crossed

    def journey(self, i: int, minimum_ticks: int) -> Journey | None:
        if (
            len(self.points) > minimum_ticks
            and self.through
            and self.exit
            and self.exit != self.entry
        ):
            return Journey(
                i,
                self.entry,
                self.exit,
                self.first,
                self.history[-1].frame,
                self.points,
            )
        return None


class QueueAxis:
    def __init__(self, points: np.ndarray):
        self.points = points
        segments = np.diff(points, axis=0)
        self.length = np.linalg.norm(segments, axis=1)
        if np.any(self.length == 0):
            raise ValueError("Zero-length queue axis")
        self.unit = segments / self.length[:, None]
        self.offsets = np.r_[0.0, np.cumsum(self.length)]

    def station(self, v):
        origins = self.points[:-1]
        dist = np.clip(((v - origins) * self.unit).sum(1), 0, self.length)
        j = np.argmin(np.linalg.norm(v - origins - self.unit * dist[:, None], axis=1))
        return dist[j] + self.offsets[j]

    def at(self, s):
        j = max(0, int(np.searchsorted(self.offsets, s)) - 1)
        return self.points[j] + self.unit[j] * (s - self.offsets[j])

    def spans(
        self, f: int, key: str, group: list[tuple[int, np.ndarray]], gap: float
    ) -> Iterator[Span]:
        ordered = sorted((self.station(v), i) for i, v in group)
        for chunk in np.split(
            np.arange(len(ordered)),
            np.where(np.diff([s for s, i in ordered]) > gap)[0] + 1,
        ):
            if len(chunk) < 2:
                continue
            a, b = ordered[chunk[0]][0], ordered[chunk[-1]][0]
            if b - a < 0.01:
                continue
            bends = [
                self.points[j]
                for j in range(1, len(self.points) - 1)
                if a < self.offsets[j] < b
            ]
            yield Span(
                f,
                key,
                [ordered[j][1] for j in chunk],
                round(float(b - a), 2),
                [self.at(a), *bends, self.at(b)],
            )


@dataclass
class BandStats:
    ids: set[int] = field(default_factory=set)
    speeds: list[float] = field(default_factory=list)
    samples: int = 0
    queued: int = 0

    def add(self, row: Sample):
        self.ids.add(row.id)
        self.samples += 1
        self.queued += bool(row.queue)
        if row.estimated_kmh is not None:
            self.speeds.append(row.estimated_kmh)


class NetworkAnalysis:
    def __init__(self, geometry: RoadGeometry, tracker: QueueTracker):
        self.geometry = geometry
        self.tracker = tracker
        self.axes = {k: QueueAxis(geometry.queue_axis(k)) for k in geometry.regions}
        self.active: dict[int, TrackPiece] = {}
        self.pieces: dict[int, int] = {}
        self.journeys: dict[int, list[Journey]] = defaultdict(list)
        self.bands: dict[str, BandStats] = defaultdict(BandStats)
        self.frames = self.observations = self.spans = self.changes = 0
        self.previous = None

    def close_piece(self, i: int):
        piece = self.active.pop(i)
        journey = piece.journey(i, self.geometry.config.recording.speed_ticks)
        if journey:
            self.journeys[i].append(journey)

    def finish(self) -> Iterator[Journey]:
        for i in list(self.active):
            self.close_piece(i)
        # Preserve the original first-seen ID order, even when tracks end out of order.
        return (journey for i in self.pieces for journey in self.journeys.get(i, ()))

    def step(
        self, frame: Frame, speeds: dict[int, float] | None = None
    ) -> NetworkFrame:
        f, obs = frame
        geometry = self.geometry
        recording = geometry.config.recording
        if self.previous is not None and f - self.previous != recording.stride:
            raise ValueError("Explicit empty frames are required at missing ticks")
        self.previous = f
        self.frames += 1
        result = NetworkFrame(f)
        ids = {row.track_id for row in obs}
        for i in self.active.keys() - ids:
            self.close_piece(i)
        groups = self.tracker.step(f, obs)
        members = {i: key for key, group in groups.items() for i in group}
        if len(members) != sum(map(len, groups.values())):
            raise ValueError(f"Ambiguous queue membership at {f}")
        if not members.keys() <= ids or not groups.keys() <= self.axes.keys():
            raise ValueError(f"Unknown queue ID or region at {f}")
        if not obs:
            return result
        result.reasons = {i: explain(self.tracker, i) for i in ids}
        points = geometry.en([(r.x, r.y) for r in obs])
        coords = geometry.ll(points)
        centers = defaultdict(list)
        for (i, kind, x, y), pt, (lon, lat) in zip(obs, points, coords, strict=True):
            if i not in self.active:
                self.active[i] = TrackPiece(f)
                self.pieces[i] = self.pieces.get(i, 0) + 1
            piece = self.active[i]
            history = piece.history
            while history and history[0].frame < f - recording.nominal_fps:
                history.popleft()
            xy = np.array([x, y])
            binding = geometry.bind(xy, pt, history, kind)
            if binding.correction:
                result.changes.append(Change(f, i, *binding.correction))
            piece.advance(Position(f, xy, binding.arm, binding.direction), pt)
            assigned = members.get(i, "")
            approach = piece.approach if binding.arm != "outside" else ""
            if assigned:
                centers[assigned].append((i, pt))
                approach = geometry.arm_by_region[assigned]
            speed = (
                speeds.get(i)
                if speeds is not None
                else piece.speed.observe(recording, binding.band, *pt)
            )
            sample = Sample(
                f,
                i,
                kind,
                *pt,
                binding.arm,
                binding.direction,
                binding.band,
                assigned,
                lon,
                lat,
                approach,
                self.pieces[i],
                speed,
            )
            result.samples.append(sample)
            if binding.band != "unresolved":
                self.bands[binding.band].add(sample)
        for key, group in centers.items():
            result.spans.extend(
                self.axes[key].spans(f, key, group, geometry.config.queue_gap_m)
            )
        self.observations += len(obs)
        self.changes += len(result.changes)
        self.spans += len(result.spans)
        return result

    def summary(self, method: str):
        return {
            "frames": self.frames,
            "method": method,
            "observations": self.observations,
            "assigned": sum(b.samples for b in self.bands.values()),
            "spans": self.spans,
            "journeys": sum(map(len, self.journeys.values())),
            "direction_changes": self.changes,
        }
