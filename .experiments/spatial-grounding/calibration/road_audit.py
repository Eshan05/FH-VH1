"""Compare the replay to visual marks. This module is never used by the estimator."""
from road_strips import pd, np, root, out, src, strip_matrix, transform, en
from road_metrics import FPS


def marks(k):
    # Independent vehicle marks from the rectified colour frames, before scoring.
    m = pd.read_csv(root / 'road_lane_checks.csv')
    strip, _, _ = strip_matrix(16)
    k[['x', 'y']] = transform(strip, en(k[['lon','lat']]))
    records = []
    used = set()
    for a in m.itertuples(index=False):
        candidates = k[k.source_frame.eq(a.source_frame)]
        error = np.hypot(candidates.x - a.x, candidates.y - a.y)
        r = candidates.loc[error.idxmin()]
        rec = a._asdict()
        rec['error_px'] = error.min()
        rec['observed_dx'] = a.next_x - a.prev_x
        if rec['error_px'] <= 24:
            key = (a.source_frame, r.track_id)
            if key in used:
                raise ValueError('Duplicate manual match')
            used.add(key)
            rec.update(track_id=r.track_id, lane=r.lane, measured_kmh=r.speed_kmh, assigned_class=r.class_name)
            ends = k[k.piece.eq(r.piece) & k.source_frame.isin([a.source_frame-36, a.source_frame+30])]
            if len(ends) == 2:
                rec['measured_dx'] = ends.x.iloc[-1] - ends.x.iloc[0]
                rec['longitudinal_kmh'] = rec['observed_dx'] / 16 * FPS / 66 * 3.6
        records.append(rec)
    return pd.DataFrame(records)


def historical(k):
    checks = pd.read_csv(src.parent / 'margin-flow/checks.csv')
    merged = pd.read_csv(src / 'merged.csv')
    lookup = {(r.source_frame, int(i)): r.track_id for r in merged.itertuples() for i in r.members.split()}
    rows = checks.rename(columns={'frame': 'source_frame'})
    rows['current'] = [lookup.get((r.source_frame, r.track_id), r.track_id) for r in rows.itertuples()]
    other = k[['source_frame', 'track_id', 'lane']].rename(columns={'track_id': 'current'})
    return rows.merge(other, on=['source_frame', 'current'], how='left', validate='m:1')


def check():
    k = pd.read_csv(out / 'positions.csv')
    for name, table in [('new', marks(k)), ('previous', historical(k))]:
        table['result'] = np.select([table.lane.isna(), table.lane.eq(table.expected)], ['unassigned', 'match'], 'conflict')
        table.to_csv(out / ('audit-'+name+'.csv'), index=False, float_format='%.3f')
        print(name, table.result.value_counts().to_dict(), table.track_id.nunique(), 'IDs')
        print(table[table.result.ne('match')].to_string(index=False))
        if 'measured_dx' in table:
            error = (table.observed_dx - table.measured_dx).abs().dropna()
            print('Displacement px',len(error), np.percentile(error, [50,90,100]))
            delta = (table.measured_kmh - table.longitudinal_kmh).abs().dropna()
            print('Longitudinal vs fitted speed |difference| km/h', len(delta), np.percentile(delta, [50,90,100]))


if __name__ == '__main__':
    check()
