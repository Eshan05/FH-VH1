"""L4 measures on the actual lane arcs. All positions are local east/north in metres."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import cv2

FPS = 30000 / 1001
MIN_GATE = 3
SLOW_KMH = 5
DWELL_S = 1
MIN_GAP, MAX_GAP = 2.5, 10.
BOUNDARY_FRACTION = .1


def sections(data, stride):
    return (data.path_id.ne(data.path_id.shift()) | data.source_frame.diff().ne(stride)).cumsum()


def distance(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def along(line, stations):
    s = distance(line)
    return np.column_stack([np.interp(stations, s, col) for col in line.T])


def subsection(line, start, end):
    s = distance(line)
    if not 0 <= start < end <= s[-1] + 1.e-6:
        raise ValueError('Range exceeds observed lane')
    return along(line, np.r_[start, s[(s > start) & (s < end)], end])


def station(points, line):
    # Project to a segment, not a vertex. The station increases in travel direction.
    v = np.diff(line, axis=0)
    s = distance(line)
    if np.any(np.diff(s) <= 0):
        raise ValueError('Degenerate lane')
    d = points[:, None, :] - line[:-1]
    t = np.clip((d * v).sum(2) / (v * v).sum(1), 0, 1)
    j = np.linalg.norm(d - t[:, :, None] * v, axis=2).argmin(1)
    return s[j] + t[np.arange(len(points)), j] * np.diff(s)[j]


def velocity(k, stride):
    # At a piece end, use the previous second, never observations beyond a gap.
    radius = max(1, round(.6 * FPS / stride))
    t = np.arange(-radius, radius + 1) * stride / FPS
    history = int(np.ceil(DWELL_S * FPS / stride))
    past = (np.arange(history+1) - history/2) * stride / FPS
    xy = k[['east', 'north']].to_numpy()
    result = np.full_like(xy, np.nan, dtype=float)
    support = np.full(len(k), 'unavailable', dtype=object)
    for _, g in k.groupby('piece'):
        if len(g) >= len(t):
            r = g.index[radius:-radius]
            support[r] = 'centred'
            for j in (0, 1):
                result[r, j] = np.correlate(xy[g.index, j], t, 'valid') / (t @ t)
        for i in range(max(history,len(g)-radius),len(g)):
            r = g.index[i]
            result[r] = past @ xy[g.index[i-history:i+1]] / (past @ past)
            support[r] = 'trailing'
    return result, support


def gate_runs(k):
    # Preserve the existing corridor and branch observations, not the old route labels.
    boundaries = k.piece.ne(k.piece.shift())
    for col in ('link', 'travel'):
        tag = k[col].fillna('')
        boundaries |= tag.ne(tag.shift())
    for _, g in k[k.travel.notna()].groupby(boundaries.cumsum()):
        if len(g) >= MIN_GATE:
            yield g


def headings(runs):
    samples = {}
    for g in runs:
        delta = g[['east', 'north']].iloc[-1].to_numpy() - g[['east', 'north']].iloc[0].to_numpy()
        norm = np.linalg.norm(delta)
        if norm > 1:
            a = g.iloc[0]
            per_path = samples.setdefault((a.link, a.travel), {})
            if a.path_id not in per_path or per_path[a.path_id][0] < norm:
                per_path[a.path_id] = (norm, delta / norm)
    result = {}
    for key, values in samples.items():
        u = np.median([item[1] for item in values.values()], axis=0)
        if np.linalg.norm(u) > .5:
            result[key] = (u / np.linalg.norm(u), len(values))
    return result


def turn(u, v):
    angle = float(np.degrees(np.arctan2(u[0]*v[1] - u[1]*v[0], u @ v)))
    if abs(angle) > 135:
        return 'reverse', angle
    return ('through' if abs(angle) <= 45 else ('left' if angle > 0 else 'right')), angle


def movements(k, runs, directions):
    gates = {}
    for g in runs:
        gates.setdefault(g.path_id.iloc[0], []).append(g)
    records = []
    for path, visits in gates.items():
        # An interruption before the entry or after the exit does not break a crossing.
        # Interrupted crossings remain in the audit, but never count as completed turns.
        for entry, exit in zip(visits, visits[1:]):
            a, b = entry.iloc[-1], exit.iloc[0]
            if a.travel != 'in' or b.travel != 'out' or a.link == b.link:
                continue
            event = k.loc[entry.index[-MIN_GATE]:exit.index[MIN_GATE-1]]
            if not event.state.eq('junction').any():
                continue
            label, deg, support = 'unknown', np.nan, 0
            if (a.link, 'in') in directions and (b.link, 'out') in directions:
                u, n = directions[a.link, 'in']
                v, m = directions[b.link, 'out']
                label, deg = turn(u, v)
                support = min(n, m)
            status = 'continuous' if a.piece == b.piece else 'gap'
            if not support:
                status = 'unknown heading'
            records.append(dict(track_id=a.track_id, path_id=path, origin=a.link, destination=b.link,
                entry_frame=a.source_frame, exit_frame=b.source_frame, first_frame=event.source_frame.iloc[0],
                last_frame=event.source_frame.iloc[-1], status=status, movement=label, angle_deg=deg,
                min_heading_paths=support, class_name=event.class_name.mode().iloc[0]))
    table = pd.DataFrame(records, columns=('track_id path_id origin destination entry_frame exit_frame '
                          'first_frame last_frame status movement angle_deg min_heading_paths class_name').split())
    table['counted'] = table.status.eq('continuous') & table.min_heading_paths.ge(2)
    return table


def medoid(lines):
    # Resample only to pick an observed line, never to create or fill a trajectory.
    xy = np.stack([along(a, np.linspace(0, distance(a)[-1], 41)) for a in lines])
    centre = np.median(xy, axis=0)
    return int(np.linalg.norm(xy - centre, axis=2).mean(1).argmin())


@dataclass
class Lane:
    link: str
    ring: np.ndarray
    axis: np.ndarray
    width: float


def locate(k, bands, directions):
    xy = k[['east', 'north']].to_numpy()
    corridor = k.state.eq('corridor')
    k['lane'] = ''
    k['envelope'] = ''
    k['station_m'] = np.nan
    k['inset_m'] = np.nan
    geometry = {}
    for name, a, b in bands:
        axis = (a + b) / 2
        width = float(np.median(np.linalg.norm(a-b, axis=1)))
        ring = np.vstack([a, b[::-1], a[:1]])
        shape = ring.astype('float32')
        inset = np.array([cv2.pointPolygonTest(shape, tuple(p), True) for p in xy])
        inside = corridor & (inset >= 0)
        links = k.loc[inside, ['link', 'travel']].value_counts()
        if not len(links) or links.iloc[0] <= .5 * links.sum():
            raise ValueError(f'Lane {name} lacks a dominant carriageway')
        link, travel = links.index[0]
        u, _ = directions[link, travel]
        if (axis[-1] - axis[0]) @ u < 0:
            axis = axis[::-1]
        geometry[name] = Lane(link, ring, axis, width)
        active = inside & k.link.eq(link) & k.travel.eq(travel)
        # A centre on a shared edge may touch both bands; neither can assign it.
        reliable = active & (inset > width * BOUNDARY_FRACTION)
        if k.loc[reliable, 'lane'].ne('').any():
            raise ValueError('Overlapping lane interiors')
        k.loc[active, 'envelope'] = name
        k.loc[active, 'inset_m'] = inset[active]
        k.loc[active, 'station_m'] = station(xy[active], axis)
        k.loc[reliable, 'lane'] = name
    return geometry


def slow_vehicles(k, geometry, stride):
    # Whole-window mobility is an offline parked-object veto, not a causal detector.
    s = k.groupby(['piece', 'envelope']).station_m
    progress = s.transform('max') - s.transform('min')
    mobile = progress > k.envelope.map({n: g.width for n, g in geometry.items()})
    eligible = mobile & k.queue_type & k.lane.ne('') & k.speed_kmh.le(SLOW_KMH)
    reset = ~eligible | k.piece.ne(k.piece.shift()) | k.lane.ne(k.lane.shift())
    samples = eligible.groupby(reset.cumsum()).cumsum()
    return eligible & ((samples-1) * stride / FPS >= DWELL_S)


def consecutive_groups(observations):
    run = []
    for a in observations:
        # Fast or uncertain vehicles split the group. Never skip an intervening one.
        if not a.slow or (run and not MIN_GAP <= a.station_m - run[-1].station_m <= MAX_GAP):
            if len(run) >= 2 and run[-1].station_m - run[0].station_m >= 3:
                yield run
            run = []
        if a.slow:
            run.append(a)
    if len(run) >= 2 and run[-1].station_m - run[0].station_m >= 3:
        yield run


def queues(k, geometry):
    records = []
    cars = k[k.queue_type & k.envelope.ne('')]
    for (frame, lane), g in cars.groupby(['source_frame', 'envelope']):
        length = distance(geometry[lane].axis)[-1]
        for group in consecutive_groups(g.sort_values('station_m').itertuples()):
            tail, head = group[0].station_m, group[-1].station_m
            records.append(dict(source_frame=frame, lane=lane, ids=' '.join(str(r.track_id) for r in group),
                   vehicles=len(group), tail_m=tail, head_m=head, span_m=head-tail,
                   near_start=tail < MAX_GAP, near_end=length-head < MAX_GAP,
                   trailing_ids=' '.join(str(r.track_id) for r in group if r.speed_basis=='trailing')))
    return pd.DataFrame(records, columns='source_frame lane ids vehicles tail_m head_m span_m near_start near_end trailing_ids'.split())


def measure(data, xy, bands):
    k = data.copy()
    if k.duplicated(['source_frame', 'track_id']).any() or not k.index.equals(pd.RangeIndex(len(k))):
        raise ValueError('Input rows must be unique and consecutively indexed')
    if not k.path_id.is_monotonic_increasing or k.groupby('path_id').source_frame.diff().le(0).any():
        raise ValueError('Sort by path then frame before projecting')
    stride = int(k.groupby('path_id').source_frame.diff().mode().iloc[0])
    k['piece'] = sections(k, stride)
    k[['east', 'north']] = xy
    runs = list(gate_runs(k))
    directions = headings(runs)
    k['gate_course_deg'] = np.nan
    for (link, travel), (u, _) in directions.items():
        k.loc[k.link.eq(link) & k.travel.eq(travel), 'gate_course_deg'] = np.degrees(np.arctan2(*u)) % 360
    moves = movements(k, runs, directions)
    geometry = locate(k, bands, directions)
    speed, k['speed_basis'] = velocity(k, stride)
    k['speed_kmh'] = np.linalg.norm(speed, axis=1) * 3.6
    k['slow'] = slow_vehicles(k, geometry, stride)
    groups = queues(k, geometry)
    return k, geometry, moves, groups
