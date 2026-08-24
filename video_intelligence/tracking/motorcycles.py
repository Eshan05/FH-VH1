"""Offline motorcycle association on raw tiled detections, before projection."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np


def _fragments(ticks, xy, confidence, high):
    by_tick = defaultdict(list)
    for i, tick in enumerate(ticks):
        by_tick[tick].append(i)

    def nearby(t, j):
        indices = np.asarray(by_tick[t])
        return indices[np.linalg.norm(xy[indices] - xy[j], axis=1) <= 85]

    previous, following = {}, {}
    for tick in sorted(by_tick):
        if tick - 1 not in by_tick or tick + 1 not in by_tick:
            continue
        options = []
        for j in by_tick[tick]:
            for i, k in product(nearby(tick - 1, j), nearby(tick + 1, j)):
                if max(confidence[i], confidence[j], confidence[k]) < high:
                    continue
                error = np.linalg.norm((xy[j] - xy[i]) - (xy[k] - xy[j]))
                if error <= 12:
                    options.append((error, i, j, k))
        # Extend a compatible earlier triple, never fork or reuse an observation.
        for _, i, j, k in sorted(options):
            if (
                following.get(i, j) == j
                and previous.get(j, i) == i
                and following.get(j, k) == k
                and previous.get(k, j) == j
            ):
                following[i] = previous[k] = j
                previous[j], following[j] = i, k

    for start in sorted(following.keys() - previous.keys()):
        path = [start]
        while path[-1] in following:
            path.append(following[path[-1]])
        yield path


def _bridges(paths, ticks, xy):
    starts = defaultdict(list)
    for j, path in enumerate(paths):
        starts[ticks[path[0]]].append(j)
    pairs = []
    for i, a in enumerate(paths):
        v = (xy[a[-1]] - xy[a[-3]]) / 2
        if np.linalg.norm(v) < 4:
            continue
        for steps in (2, 3):
            for j in starts.get(ticks[a[-1]] + steps, ()):
                b = paths[j]
                w = (xy[b[2]] - xy[b[0]]) / 2
                if v @ w <= 0 or np.linalg.norm(w) < 4:
                    continue
                distance = xy[b[0]] - xy[a[-1]]
                if max(np.linalg.norm(distance - steps * u) for u in (v, w)) <= 12:
                    pairs.append((i, j))
    ends = Counter(i for i, _ in pairs)
    beginnings = Counter(j for _, j in pairs)
    return {j: i for i, j in pairs if ends[i] == beginnings[j] == 1}


def link(
    ticks: np.ndarray, xy: np.ndarray, confidence: np.ndarray, high: float
) -> np.ndarray:
    """Return one ID per proposal (0 = unconfirmed), at 4K and ~5 samples/s.

    Ticks count scheduled samples including misses. A uniquely supported gap
    preserves identity, not position: no interpolated rows are emitted.
    """
    paths = list(_fragments(ticks, xy, confidence, high))
    parent = _bridges(paths, ticks, xy)
    ids = np.zeros(len(ticks), dtype=np.int64)
    for i, path in enumerate(paths):
        # Paths start in chronological order, so a predecessor is already labelled.
        ids[path] = ids[paths[parent[i]][0]] if i in parent else i + 1
    return ids
