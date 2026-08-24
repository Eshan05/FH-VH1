"""Offline association methods. All consume the same immutable proposal indices."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .motorcycles import link

if TYPE_CHECKING:
    from .tiled import Capture

HIGH = 0.35
LIGHT = frozenset({"car", "van", "tricycle"})
DEFAULT_TRACKING = "reconciled"


def fasttrack(capture: "Capture") -> np.ndarray:
    return capture.native


def _motion(capture, indices, high=HIGH):
    r = capture.recording
    if (r.width, r.height) != (3840, 2160) or not np.isclose(
        r.stride * r.seconds_per_nominal_second / r.nominal_fps, 0.2, rtol=0.002
    ):
        raise ValueError("Motion linking needs native 4K at 5 samples/s")
    proposals = capture.detections[indices]
    xy = (proposals[:, 1:3] + proposals[:, 3:5]) / 2
    ticks = (proposals[:, 0] - capture.alignment[0, 0]) / r.stride
    return link(ticks, xy, proposals[:, 5], high)


def linked(capture: "Capture") -> np.ndarray:
    """Original motorcycle linker; leave the remaining FastTrack histories alone."""
    cls = capture.names.index("motorcycle")
    raw, native = capture.detections, capture.native
    indices = np.flatnonzero(raw[:, 6] == cls)
    ids = _motion(capture, indices)
    claimed = indices[ids > 0]
    riders = np.column_stack(
        (raw[claimed], ids[ids > 0] + native[:, 7].max(initial=0), claimed)
    )
    rows = np.vstack((native[native[:, 6] != cls], riders))
    # EDNet may give one exact box multiple class scores. Resolve only
    # identical source boxes (not nearby vehicles or overlapping lanes).
    # Prefer a confirmed rider, then the best-supported FastTrack history.
    _, ids = np.unique(rows[:, 7], return_inverse=True)
    support = np.bincount(ids, weights=rows[:, 5])
    order = np.lexsort((ids, -support[ids], rows[:, 6] != cls))
    keys = raw[rows[order, 8].astype(int), :5]
    _, first = np.unique(keys, axis=0, return_index=True)
    return rows[order[first]]


def _overlap(boxes, other):
    """IoU veto for new proposals only. Never suppress an existing observation."""
    low = np.maximum(boxes[:, None, :2], other[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], other[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=2)
    a = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    b = (other[:, 2:] - other[:, :2]).prod(axis=1)
    return intersection > 0.5 * (a[:, None] + b - intersection)


def _pool(capture, rows, anchored):
    """One light-vehicle proposal per box. Resolve ownership before Kalman edits."""
    raw = capture.detections
    family = [k for k, name in enumerate(capture.names) if name in LIGHT]
    boxes, key = np.unique(raw[:, :5], axis=0, return_inverse=True)
    slots = np.full(len(boxes), -1, dtype=int)
    used = key[rows[:, 8].astype(int)]
    slots[used] = np.arange(len(rows))
    owner = np.zeros(len(boxes), dtype=int)
    owner[used] = np.where(np.isin(rows[:, 6], family), rows[:, 7], -1)
    candidates = np.flatnonzero(np.isin(raw[:, 6], family))
    best = candidates[np.argsort(-raw[candidates, 5], kind="stable")]
    ids, first = np.unique(key[best], return_index=True)
    selected = best[first]
    keep = (owner[ids] > 0) & anchored
    # Class-specific NMS can leave two slightly different boxes for one vehicle.
    # Give existing owners priority, then the higher score within each tick.
    for group in np.split(
        np.arange(len(ids)), np.flatnonzero(np.diff(boxes[ids, 0])) + 1
    ):
        free = group[owner[ids[group]] == 0]
        if not len(free):
            continue
        f = boxes[ids[group[0]], 0]
        start, end = np.searchsorted(boxes[:, 0], [f, f + 1])
        occupied = boxes[start:end, 1:5][owner[start:end] != 0]
        free = free[np.argsort(-raw[selected[free], 5], kind="stable")]
        xyxy = boxes[ids[free], 1:5]
        shadow = _overlap(xyxy, occupied).any(axis=1)
        shadow |= np.tril(_overlap(xyxy, xyxy), -1).any(axis=1)
        keep[free] = ~shadow
    return selected[keep], owner[ids[keep]], slots[ids[keep]]


def _supported(points, proposals, stride):
    """Allow weak interiors only between nearby confirmed observations."""
    strong = np.flatnonzero(proposals[points, 5] >= HIGH)
    if len(strong) < 2:
        return
    ticks = proposals[points, 0] / stride
    # At 5 Hz, require renewed support within two seconds. Keep at most the
    # two observed neighbours of either end, as in the triple-based control.
    for group in np.split(strong, np.flatnonzero(np.diff(ticks[strong]) > 10) + 1):
        if len(group) >= 2:
            yield points[
                (ticks >= ticks[group[0]] - 2) & (ticks <= ticks[group[-1]] + 2)
            ]


def _parts(paths, owners, population):
    for path in np.unique(paths[(owners == 0) & (paths > 0)]):
        points = np.flatnonzero(paths == path)
        counts = Counter(owners[points])
        # A native ID with any evidence elsewhere is a barrier, not a join.
        barriers = [k for k, n in counts.items() if k and n != population[k]]
        blocked = np.isin(owners[points], barriers)
        for part in np.split(points, np.flatnonzero(blocked)):
            if len(part) and owners[part[0]] in barriers:
                part = part[1:]
            if len(part) >= 5 and (owners[part] == 0).any():
                yield part


def _isolated(rows, population, stride):
    """Repeated IDs with no pair within the linker's two-miss tolerance."""
    order = np.lexsort((rows[:, 0], rows[:, 7]))
    ids, frames = rows[order, 7], rows[order, 0]
    close = (np.diff(ids) == 0) & (np.diff(frames) <= 3 * stride)
    supported = set(ids[1:][close])
    return [i for i, n in population.items() if n > 1 and i not in supported]


def _travel(proposal):
    # Require sustained travel (one box diagonal) with stable scale.
    # This excludes parked duplicates and short runs of weak clutter.
    center = (proposal[:, 1:3] + proposal[:, 3:5]) / 2
    size = np.linalg.norm(proposal[:, 3:5] - proposal[:, 1:3], axis=1)
    return (
        np.count_nonzero(proposal[:, 5] >= HIGH) >= 2
        and np.linalg.norm(center[-1] - center[0]) >= np.median(size)
        and size.max() <= 1.5 * size.min()
    )


def _reconcile(rows, candidates, slots, paths, stride):
    """Repair an isolated FastTrack reacquisition inside an observed path.

    Run after recovery: a rejected join must never discard a confirmed box.
    A continuous native history on another path remains an absolute veto.
    """
    population = Counter(rows[:, 7])
    isolated = _isolated(rows, population, stride)
    ids = np.zeros(len(slots), dtype=int)
    assigned = slots >= 0
    ids[assigned] = rows[slots[assigned], 7]
    for path in np.unique(paths[(paths > 0) & np.isin(ids, isolated)]):
        points = np.flatnonzero(paths == path)
        if len(points) < 5 or not assigned[points].all():
            continue
        proposal = candidates[points]
        if not _travel(proposal):
            continue
        counts = Counter(ids[points])
        complete = [i for i, n in counts.items() if n == population[i]]
        conflicts = [i for i in counts if i not in complete]
        if not complete or not conflicts or not set(conflicts).issubset(isolated):
            continue
        # Require two measured neighbours on both sides of a single stale
        # attachment. Never extrapolate at an endpoint or through a gap.
        misplaced = np.flatnonzero(np.isin(ids[points], conflicts))
        if len(misplaced) != 1:
            continue
        j = misplaced[0]
        if (
            2 <= j < len(points) - 2
            and proposal[j + 2, 0] - proposal[j - 2, 0] == 4 * stride
        ):
            rows[slots[points], 7] = complete[0]


@dataclass(frozen=True)
class Recovery:
    """Add observed light vehicles to linked; preserve every measured source box."""

    anchors: bool = True
    chain_support: bool = False
    revisit_isolated: bool = False

    def __call__(self, capture: "Capture") -> np.ndarray:
        rows = linked(capture)
        stride = capture.recording.stride
        indices, owners, slots = _pool(capture, rows, self.anchors)
        paths = _motion(capture, indices, high=0 if self.chain_support else HIGH)
        population = Counter(rows[:, 7])
        next_id = int(
            max(rows[:, 7].max(initial=0), capture.native[:, 7].max(initial=0))
        )
        blocks = [rows]
        count = len(rows)
        candidates = capture.detections[indices]
        for points in _parts(paths, owners, population):
            parts = (
                _supported(points, candidates, stride)
                if self.chain_support
                else (points,)
            )
            for part in parts:
                missing = part[slots[part] < 0]
                if len(part) < 5 or not len(missing) or not _travel(candidates[part]):
                    continue
                anchors = Counter(i for i in owners[part] if i)
                if any(n != population[i] for i, n in anchors.items()):
                    continue
                if anchors:
                    identity = next(iter(anchors))
                else:
                    next_id += 1
                    identity = next_id
                occupied = slots[part]
                rows[occupied[occupied >= 0], 7] = identity
                src = indices[missing]
                slots[missing] = np.arange(count, count + len(src))
                count += len(src)
                blocks.append(
                    np.column_stack(
                        (capture.detections[src], np.full(len(src), identity), src)
                    )
                )
        result = np.vstack(blocks)
        if self.revisit_isolated:
            _reconcile(result, candidates, slots, paths, stride)
        return result


# Each callable returns the native nine-column layout, including the absolute
# detector row. No function receives a label file, road region or clip number.
TRACKING: dict[str, Callable[["Capture"], np.ndarray]] = {
    "fasttrack": fasttrack,
    "linked": linked,
    "recover": Recovery(anchors=False),
    "anchored": Recovery(),
    "sustained": Recovery(chain_support=True),
    "reconciled": Recovery(chain_support=True, revisit_isolated=True),
}
