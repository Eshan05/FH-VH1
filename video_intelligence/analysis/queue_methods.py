"""One state instance per method and run, stepping through registered frames once."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

import cv2
import numpy as np

from ..shared.level_config import L4Config
from ..shared.level_inputs import Frame, Observation
from ..shared.road_geometry import RoadGeometry, inside, transform

Groups = dict[str, set[int]]
DEFAULT_QUEUE = "continuity"
LARGE = frozenset(("bus", "car", "truck", "van"))
# Fixed normalized strip coordinate system, independent of source resolution.
WIDTH, LENGTH = 64, 320


class QueueTracker(Protocol):
    def step(self, f: int, obs: list[Observation]) -> Groups: ...


class Reasons(NamedTuple):
    arrival: str = ""
    extension: str = ""


def explain(tracker: QueueTracker, track_id: int) -> Reasons:
    """Read the current tick only. A plug-in with just step() has no trace."""
    return Reasons(
        getattr(tracker, "arrival_reasons", {}).get(track_id, ""),
        getattr(tracker, "extension_reasons", {}).get(track_id, ""),
    )


@dataclass(frozen=True)
class QueueMethod:
    start: Callable[[RoadGeometry], QueueTracker]

    def __call__(
        self, tracks: Iterable[Frame], geometry: RoadGeometry | None = None
    ) -> dict[int, Groups]:
        """Sparse replay adapter for comparisons and existing experiments."""
        tracker = self.start(geometry or RoadGeometry(L4Config.load()))
        result = {}
        for f, obs in tracks:
            groups = tracker.step(f, [Observation(*row) for row in obs])
            if groups:
                result[f] = groups
        return result


@dataclass
class ApproachHistory:
    first: float
    minimum: float
    recent: deque[tuple[int, float]] = field(default_factory=deque)


class Arrival:
    """Slow pairs that made progress before slowing in the same strip."""

    def __init__(self, geometry: RoadGeometry):
        self.recording = geometry.config.recording
        self.q = geometry.config.queue
        strip = np.float32([[0, 0], [WIDTH, 0], [WIDTH, LENGTH], [0, LENGTH]])
        self.matrices = {
            k: cv2.getPerspectiveTransform(p, strip)
            for k, p in geometry.regions.items()
        }
        self.history: dict[str, dict[int, ApproachHistory]] = {
            k: {} for k in self.matrices
        }
        self.previous: Groups = {}
        self.first_frame = None
        self.arrival_reasons: dict[int, str] = {}

    def step(self, f: int, obs: list[Observation]) -> Groups:
        if self.first_frame is None:
            self.first_frame = f
        q = self.q
        fps = self.recording.nominal_fps
        stride = self.recording.stride
        heavy = [r for r in obs if r.kind in LARGE]
        ready = f - self.first_frame >= q.window_seconds * fps
        reasons = self.arrival_reasons = {
            r.track_id: "outside surveyed strips"
            if r.kind in LARGE
            else "class not eligible"
            for r in obs
        }
        points = np.array([(r.x, r.y) for r in heavy])
        groups = {}
        for key, matrix in self.matrices.items():
            prev = self.previous.get(key, set())
            history = {
                i: h
                for i, h in self.history[key].items()
                if f - h.recent[-1][0] <= q.gap_ticks * stride
            }
            self.history[key] = history
            slow = []
            projected = transform(matrix, points) if heavy else []
            for row, (x, y) in zip(heavy, projected, strict=True):
                if not (0 <= x < WIDTH and 0 <= y < LENGTH):
                    continue
                i = row.track_id
                if i not in history:
                    history[i] = ApproachHistory(y, y)
                h = history[i]
                h.minimum = min(h.minimum, y)
                h.recent.append((f, y))
                while f - h.recent[0][0] > fps:
                    h.recent.popleft()
                dt = f - h.recent[0][0]
                if dt < q.min_ticks * stride:
                    reason = "insufficient history"
                elif y - h.minimum < q.advance:
                    reason = "insufficient forward progress"
                elif y - h.first < q.net:
                    reason = "insufficient net progress"
                else:
                    speed = (y - h.recent[0][1]) * fps / dt / LENGTH
                    if speed < q.reverse:
                        reason = "reverse motion"
                    elif speed > (q.arrival_keep if i in prev else q.arrival_entry):
                        reason = "above slow threshold"
                    else:
                        slow.append((y, x, i))
                        reason = "no matching slow pair"
                reasons[i] = f"{key}: {reason}"
            members = set()
            for y, x, i in slow:
                for z, w, j in slow:
                    if (
                        q.arrival_min < z - y <= q.arrival_max
                        and abs(x - w) < q.arrival_side
                    ):
                        members.update((i, j))
            if members:
                groups[key] = members
        self.previous = groups
        for key, group in groups.items():
            for i in group:
                reasons[i] = f"{key}: " + ("slow pair" if ready else "warming up")
        return groups if ready else {}


class Axis(NamedTuple):
    origin: np.ndarray
    rotation: np.ndarray
    length: float
    width: float


def basis(p: np.ndarray) -> Axis:
    a, b = p.reshape(2, 2, 2).mean(1)
    u = b - a
    length = np.linalg.norm(u)
    return Axis(
        b, np.array([u, [-u[1], u[0]]]) / length, length, np.linalg.norm(p[2] - p[3])
    )


@dataclass
class EntryHistory:
    region: str
    first: float
    entered: bool = False
    recent: deque[tuple[int, float, float]] = field(default_factory=deque)


class Continuity:
    """Extend an established arrival group across the surveyed boundary."""

    def __init__(self, geometry: RoadGeometry):
        self.arrival = Arrival(geometry)
        self.geometry = geometry
        self.axes = {key: basis(p) for key, p in geometry.incoming.items()}
        self.tracks: dict[int, EntryHistory] = {}
        self.prev: set[int] = set()
        self.extension_reasons: dict[int, str] = {}

    @property
    def arrival_reasons(self):
        return self.arrival.arrival_reasons

    def step(self, f: int, obs: list[Observation]) -> Groups:
        groups = self.arrival.step(f, obs)
        q = self.geometry.config.queue
        fps = self.geometry.config.recording.nominal_fps
        stride = self.geometry.config.recording.stride
        self.tracks = {
            i: h
            for i, h in self.tracks.items()
            if f - h.recent[-1][0] <= q.gap_ticks * stride
        }
        slow = {k: [] for k in self.axes}
        reasons = self.extension_reasons = {}
        for i, kind, x, y in obs:
            if kind not in LARGE and kind != "tricycle":
                reasons[i] = "class not eligible"
                continue
            xy = (float(x), float(y))
            history = self.tracks.get(i)
            if history is None:
                key = next(
                    (k for k in self.axes if inside(self.geometry.regions[k], xy)), None
                )
                if key is None:
                    reasons[i] = "no active inbound history"
                    continue
            else:
                key = history.region
            origin, rot, length, width = self.axes[key]
            s, lateral = rot @ (xy - origin)
            on_road = inside(self.geometry.regions[key], xy)
            central = inside(self.geometry.core, xy)
            if (
                not on_road
                and not central
                and (s > width or abs(lateral) > q.lateral_limit * width)
            ):
                self.tracks.pop(i, None)
                reasons[i] = f"{key}: left approach"
                continue
            if history is None:
                history = self.tracks[i] = EntryHistory(key, s)
            elif s - history.first >= q.progress * length and s <= width:
                history.entered = True
            h = history.recent
            h.append((f, s, lateral))
            while f - h[0][0] > q.window_seconds * fps:
                h.popleft()
            dt = f - h[0][0]
            if not history.entered:
                reasons[i] = f"{key}: insufficient entry progress"
                continue
            if dt < q.min_ticks * stride:
                reasons[i] = f"{key}: insufficient history"
                continue
            if not (central or on_road):
                reasons[i] = f"{key}: outside approach and junction"
                continue
            ds = s - h[0][1]
            dl = lateral - h[0][2]
            scale = fps / dt / length
            if ds * scale < q.reverse:
                reasons[i] = f"{key}: reverse motion"
                continue
            if np.hypot(ds, dl) * scale > (
                q.keep_speed if i in self.prev else q.entry_speed
            ):
                reasons[i] = f"{key}: above slow threshold"
                continue
            if not on_road and abs(lateral) > width * q.lateral_limit:
                reasons[i] = f"{key}: beyond lateral limit"
                continue
            slow[key].append((s, lateral, i, not on_road))
            reasons[i] = f"{key}: no matching boundary pair"
        self.prev = set()
        # Never feed extension IDs back into arrival's hysteresis state.
        result = groups.copy()
        for key, group in slow.items():
            width = self.axes[key].width
            pairs = set()
            for s, x, i, a in group:
                for t, y, j, b in group:
                    if (
                        (a or b)
                        and q.min_spacing * width < t - s <= q.max_spacing * width
                        and abs(x - y) < q.side_gap * width
                    ):
                        pairs.update((i, j))
            self.prev.update(pairs)
            for i in pairs:
                reasons[i] = f"{key}: " + (
                    "boundary pair" if key in groups else "no established arrival group"
                )
            if key in groups:
                result[key] = groups[key] | pairs
        return result


arrival = QueueMethod(Arrival)
continuity = QueueMethod(Continuity)
QUEUE_METHODS = {"arrival": arrival, "continuity": continuity}
