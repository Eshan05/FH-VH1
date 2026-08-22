"""Offline L4 replay. Keep the previously published class-flow tables untouched."""
from register import H, features, en, transform
from road_metrics import (FPS, distance, measure, medoid, subsection, gate_runs, headings,
                          slow_vehicles, queues, np, pd)
from road_strips import root, cal, model, lanes, src, out, ll, T, json


def hypotheses():
    from transfer import f, pose, road_h, altitude, map_pose, local_map
    for name, h in [('relative', pose.relative_altitude_m), ('road', road_h), ('terrain', altitude)]:
        matrix = local_map(f, h, map_pose(f, h))
        if name == 'road' and not np.allclose(matrix, T, atol=1.e-6, rtol=0):
            raise ValueError('Road-fit calibration changed; check prior replay')
        yield name, h, matrix


def observations():
    k = pd.read_csv(src/'tracks.csv').sort_values(['path_id', 'source_frame']).reset_index(drop=True)
    # Preserve coarse positions where no lane can be seen. Never carry over the old
    # speed or group signal, nor use the previous lane or route as a target.
    k['side_hint'] = k.position.where(k.position.isin(['median-side', 'outer-side', 'beyond-edge', 'edge']))
    pixels = transform(np.linalg.inv(H), en(k[['lon', 'lat']]))
    k = k.drop(columns='lon lat position lane route slow queue_candidate speed_kmh'.split())
    return k, pixels


def frame_metrics(k, geometry, groups):
    index = pd.MultiIndex.from_product([sorted(k.source_frame.unique()), sorted(geometry)],
                                      names=['source_frame', 'lane'])
    active = k[k.lane.ne('')].groupby(index.names)
    summary = active.agg(centres=('track_id', 'size'), measured=('speed_kmh', 'count'),
                         trailing=('speed_basis',lambda g:g.eq('trailing').sum()),
                         median_kmh=('speed_kmh', 'median'), slow=('slow', 'sum')).reindex(index)
    jam = groups.groupby(index.names).agg(groups=('ids', 'size'), max_span_m=('span_m', 'max'))
    df = summary.join(jam)
    for col in ['centres', 'measured', 'trailing', 'slow', 'groups']:
        df[col] = df[col].fillna(0).astype(int)
    return df.reset_index()


def compare(groups):
    def pairs(r):
        ids = r.ids.split()
        return {(r.source_frame, r.lane, a, b) for a, b in zip(ids, ids[1:])}
    common = set.intersection(*[set().union(*(pairs(r) for r in g.itertuples())) for g in groups.values()])
    for g in groups.values():
        g['shared_pairs'] = [len(common & pairs(r)) for r in g.itertuples()]
        g['support'] = np.select([g.shared_pairs.eq(g.vehicles-1), g.shared_pairs.gt(0)],
                                 ['all pairs', 'some pairs'], 'no pairs')


def feature(role, kind, xy, **p):
    coords = ll(xy)
    if kind == 'Polygon':
        if not np.array_equal(coords[0], coords[-1]):
            raise ValueError('Open polygon')
        if np.sum(xy[:-1, 0]*xy[1:, 1] - xy[:-1, 1]*xy[1:, 0]) < 0:
            coords = coords[::-1]
        coords = [coords.tolist()]
    else:
        coords = coords.tolist()
    return {'type': 'Feature', 'properties': {'role': role, **p},
            'geometry': {'type': kind, 'coordinates': coords}}


def save_layer(name, items):
    layer = {'type': 'FeatureCollection', 'name': name, 'calibration': cal,
             'attribution': 'Map fit: OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright',
             'features': items}
    (out/f'{name}.geojson').write_text(json.dumps(layer, allow_nan=False, separators=(',', ':')))


def network(k, geometry, moves, groups):
    items = []
    for feat in features:
        fields = dict(feat['properties'])
        role = fields.pop('role')
        if role not in ('estimated link', 'side approach', 'painted edge'):
            continue
        geom = feat['geometry']
        coords = geom['coordinates'][0] if geom['type'] == 'Polygon' else geom['coordinates']
        if role == 'estimated link':
            osm = k.loc[k.link.eq(fields['link']), 'osm_way'].dropna().unique()
            if len(osm) == 1:
                fields['osm_way'] = int(osm[0])
        items.append(feature(role, geom['type'], transform(model, en(coords)), **fields))
    for lane, g in geometry.items():
        a = k[k.lane.eq(lane)]
        items.append(feature('lane', 'Polygon', g.ring, lane=lane, link=g.link, samples=len(a),
                  tracks=int(a.track_id.nunique()), speed_samples=int(a.speed_kmh.count()),
                  median_kmh=round(float(a.speed_kmh.median()), 2)))
        items.append(feature('lane axis', 'LineString', g.axis, lane=lane, link=g.link,
                  length_m=round(distance(g.axis)[-1], 3)))
    continuous = moves[moves.status.eq('continuous')]
    for (origin, destination), events in continuous.groupby(['origin', 'destination']):
        paths = []
        for e in events.itertuples():
            data = k[k.path_id.eq(e.path_id) & k.source_frame.between(e.first_frame, e.last_frame)]
            if data.piece.nunique() != 1:
                raise ValueError('Cannot draw across a gap')
            pts = data[['east', 'north']].to_numpy()
            paths.append(pts)
            items.append(feature('crossing', 'LineString', pts, track=e.track_id, path=e.path_id,
                         origin=origin, destination=destination, movement=e.movement,
                         first_frame=e.first_frame, last_frame=e.last_frame, counted=e.counted))
        j = medoid(paths)
        a = events.iloc[j]
        items.append(feature('desire line', 'LineString', paths[j], origin=origin, destination=destination,
                   movement=a.movement, observations=len(events), count=int(events.counted.sum()),
                   representative=int(a.track_id), counted=bool(a.counted)))
    for r in groups.itertuples(index=False):
        line = subsection(geometry[r.lane].axis, r.tail_m, r.head_m)
        items.append(feature('slow group', 'LineString', line, **r._asdict()))
    save_layer('network', items)


def point_export(k, moves, groups):
    k[['lon', 'lat']] = ll(k[['east', 'north']])
    k['side_hint'] = k.side_hint.where(k.lane.eq(''))
    k['candidate_lane'] = k.envelope
    k['time_s'] = k.source_frame * (1 / FPS)
    k['movement'] = ''
    k['queue_member'] = False
    for r in moves[moves.status.eq('continuous')].itertuples():
        sample = k.path_id.eq(r.path_id) & k.source_frame.between(r.first_frame, r.last_frame)
        k.loc[sample, 'movement'] = r.movement if r.counted else 'single observation'
    for q in groups.itertuples():
        members = k.source_frame.eq(q.source_frame) & k.track_id.isin([int(i) for i in q.ids.split()])
        k.loc[members, 'queue_member'] = True
    k['osm_way'] = k.osm_way.astype('Int64')
    cols = ('source_frame time_s track_id path_id piece class_name class_status state link approach travel '
            'direction motion gate_course_deg osm_way side_hint candidate_lane lane station_m inset_m '
            'speed_kmh speed_basis slow queue_member movement lon lat').split()
    k[cols].to_csv(out/'positions.csv', index=False, float_format='%.8f')
    points = []
    for p in json.loads(k[cols].to_json(orient='records', double_precision=8)):
        xy = [p.pop('lon'), p.pop('lat')]
        points.append({'type':'Feature', 'properties': {a:b for a,b in p.items() if b is not None and b != ''},
                       'geometry':{'type':'Point', 'coordinates':xy}})
    save_layer('positions', points)


def run():
    out.mkdir(exist_ok=True)
    data, pixels = observations()
    groups, meta, metrics, events = {}, [], [], []
    results, centred = {}, {}
    for name, h, matrix in hypotheses():
        tx = matrix @ np.linalg.inv(T)
        bands = [(l, transform(tx, a), transform(tx, b)) for l, a, b in lanes()]
        k, geometry, m, q = measure(data, transform(matrix, pixels), bands)
        groups[name] = q
        old = k.copy()
        old.loc[old.speed_basis.eq('trailing'), 'speed_kmh'] = np.nan
        stride = int(old.groupby('path_id').source_frame.diff().mode().iloc[0])
        old['slow'] = slow_vehicles(old,geometry,stride)
        centred[name] = queues(old,geometry).drop(columns='trailing_ids')
        results[name] = (k, geometry, m)
        metrics.append(frame_metrics(k, geometry, q).assign(model=name))
        events.append(m.assign(model=name))
        active = k[k.lane.ne('')]
        good = m[m.counted]
        meta.append(dict(model=name, height_m=h, lane_samples=len(active), lane_ids=active.track_id.nunique(),
                         median_kmh=active.speed_kmh.median(), through=good.movement.eq('through').sum(),
                         left=good.movement.eq('left').sum(), right=good.movement.eq('right').sum(),
                         groups=len(q), frames=q.source_frame.nunique(), peak_m=q.span_m.max()))
    compare(groups)
    compare(centred)
    pd.concat([g.assign(model=name) for name,g in centred.items()]).to_csv(
        out/'centred-queues.csv',index=False,float_format='%.6f')
    nominal, geometry, m = results['road']
    for row in meta:
        name = row['model']
        k = results[name][0]
        row['lane_differences'] = k.lane.ne(nominal.lane).sum()
        row['shared_frames'] = groups[name].loc[groups[name].shared_pairs.gt(0), 'source_frame'].nunique()
    summary = pd.DataFrame(meta)
    print(summary.round(2).to_string(index=False))
    summary.to_csv(out/'sensitivity.csv', index=False, float_format='%.6f')
    pd.concat(metrics).to_csv(out/'lanes.csv', index=False, float_format='%.5f')
    pd.concat(events).to_csv(out/'movements.csv', index=False, float_format='%.5f')
    pd.concat([q.assign(model=name) for name, q in groups.items()]).to_csv(
        out/'queues.csv', index=False, float_format='%.6f')
    courses = []
    for (link, travel), (v, n) in headings(gate_runs(nominal)).items():
        courses.append(dict(link=link, travel=travel, heading_deg=np.degrees(np.arctan2(*v)) % 360, paths=n))
    pd.DataFrame(courses).to_csv(out/'headings.csv', index=False, float_format='%.3f')
    network(nominal, geometry, m, groups['road'])
    point_export(nominal, m, groups['road'])


if __name__ == '__main__':
    run()
