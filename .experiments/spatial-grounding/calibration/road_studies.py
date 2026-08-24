"""Road studies. See README.md for study names."""

from register import H, features, en, transform, pair, side
from road_metrics import FPS, distance, measure, medoid, subsection, gate_runs, headings, slow_vehicles, queues, np, pd, SLOW_KMH, DWELL_S
from road_base import root, cal, model, lanes, src, out, ll, T, json, View, cv2, images, CX, CY, PPM, ends, mat, repo, capfile, strip_matrix, stabilization, BG, DARK, LIGHT, INK, GOLD, TURNS, LANES, W, DRAW_H as VIDEO_H, STRIP, movie, line, text, titles, pixels
import sys

# --- road_flow ---
# Offline L4 replay. Keep the previously published class-flow tables untouched.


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


def run_road_flow():
    run()


# --- road_envelope ---
# Secondary visible-body extent, independent of movement / queue decisions.


KEY = ['source_frame','track_id']


def estimates(view):
    # Substitute the merged box only when it is the recorded observation for that key.
    raw = pd.read_csv(repo/'artifacts/l3/approach30/kinematics.csv')
    merged = pd.read_csv(src/'merged.csv')
    cols = KEY + ['x1','y1','x2','y2','center_x','center_y']
    boxes = pd.concat([raw[cols], merged[cols]], ignore_index=True).drop_duplicates(KEY,keep='last')
    positions = view.tracks[view.tracks.lane.notna()]
    data = pd.read_csv(src/'tracks.csv')[KEY+['queue_type','center_x','center_y']]
    eligible = positions.merge(data[data.queue_type],on=KEY,validate='1:1')
    obs = eligible.merge(boxes, on=KEY, suffixes=('_tracked',''),validate='1:1')
    same = np.hypot(obs.center_x_tracked-obs.center_x,obs.center_y_tracked-obs.center_y) < .1
    obs = obs[same]
    return box_sizes(view, obs)


def box_sizes(view, obs):
    estimates = []
    for r in obs.itertuples():
        if r.x1<=1 or r.y1<=1 or r.x2>=3839 or r.y2>=2159:
            continue
        p,u,v = ends(view,r)
        im = transform(np.linalg.inv(T @ view.mats[r.source_frame]),[p+u/2,p-u/2,p+v/2,p-v/2])
        # |J| maps lane-aligned rectified length/width to the detector's x/y spans.
        # This is a visible-plane approximation, not a 3-D cuboid or contact footprint.
        jac = np.abs(np.column_stack([im[0]-im[1],im[2]-im[3]]))
        extent = np.array([r.x2-r.x1,r.y2-r.y1])
        chord = np.min(extent/np.maximum(jac[:,0],1.e-8))
        length,width = np.nan,np.nan
        if np.linalg.cond(jac)<=10:
            length,width = np.linalg.solve(jac,extent)
            if not 0 < width < length:
                length,width = np.nan,np.nan
        estimates.append(dict(source_frame=r.source_frame,track_id=r.track_id,piece=r.piece,
                              length=length, width=width, chord=chord))
    result = pd.DataFrame(estimates, columns=KEY+['piece','length','width','chord'])
    result['median_length'] = result.groupby('piece').length.transform('median')
    return result


def edge(strip, half, sign):
    # Search near the ends of the box chord, not over the entire roof. Give a broad
    # colour step across the vehicle more weight than isolated specular highlights.
    xs = np.arange(max(3,round(.55*half)), min(CX-3,round(1.12*half)))
    if len(xs)<5:
        return np.nan
    p = CX + sign*xs
    contrast = np.abs(strip[:,p+2,:] - strip[:,p-2,:]).mean(2)
    profile = np.minimum(contrast,70).mean(0)
    j = np.convolve(profile,[.25,.5,.25],'same').argmax()
    evidence = contrast[:,max(0,j-3):j+4].max(1)>24
    if evidence.mean() < .6 or profile[j] < 20:
        return np.nan
    return xs[j] / PPM


def image_edges(view, raw, r):
    m = mat(view, r)
    m[1] -= (CY-13)*m[2]
    strip = cv2.warpPerspective(raw, m, (2*CX,27)).astype('float32')
    half = r.chord * PPM/2
    return edge(strip,half,-1),edge(strip,half,1)


def consensus(chord, visible):
    # No extrapolation from one method if the other is absent or strongly disagrees.
    half = chord/2
    if not np.isfinite(visible) or abs(visible-half) > half/3:
        return np.nan
    return (visible + half) / 2


def body_edges(view, sizes):
    observations = view.tracks.merge(sizes,on=KEY+['piece'],validate='1:1')
    rows = []
    for stamp, raw in images(observations.source_frame):
        for r in observations[observations.source_frame.eq(stamp)].itertuples():
            rows.append([stamp,r.track_id,*image_edges(view,raw,r)])
    edges = pd.DataFrame(rows,columns=KEY+['rear','front'])
    sizes = sizes.merge(edges,on=KEY,validate='1:1')
    sizes.to_csv(out/'endpoints.csv',index=False,float_format='%.6f')
    return sizes


def evaluate(sizes, cohort='marks'):
    table = pd.read_csv(root/f'road_end_{cohort}.csv')
    records = []
    index = sizes.set_index(KEY)
    for r in table.itertuples():
        for endpoint,track,observed in [('rear',r.tail_id,CX-r.rear_x),('front',r.head_id,r.front_x-CX)]:
            key = r.source_frame,track
            record = dict(source_frame=r.source_frame,track_id=track,endpoint=endpoint,
                          measured_m=observed/PPM)
            if key in index.index:
                z = index.loc[key]
                record.update(chord_m=z.chord/2,fit_m=z.length/2,median_fit_m=z.median_length/2,
                              edge_m=z[endpoint],paired_m=consensus(z.chord,z[endpoint]))
            records.append(record)
    audit = pd.DataFrame(records)
    dest = 'audit' if cohort=='marks' else cohort
    audit.to_csv(out/f'ends-{dest}.csv',index=False,float_format='%.4f')
    print(cohort,'marked edges',audit.measured_m.count())
    audit['chord_same'] = audit.chord_m.where(audit.paired_m.notna())
    for name in ['chord_m','fit_m','median_fit_m','edge_m','paired_m','chord_same']:
        errors = (audit[name] - audit.measured_m).abs().dropna()
        if len(errors):
            print(name,len(errors),'px',np.round(PPM*np.percentile(errors,[50,90,100]),2))


def outline(view, sizes):
    from road_studies import feature, save_layer
    index = sizes.set_index(KEY)
    records, shapes = [], []
    for q in view.groups.itertuples():
        scale = view.scale[q.model]/view.scale['road']
        ids = q.ids.split()
        line = view.lanes[q.lane]
        offsets = []
        for track,side in [(ids[0],'rear'),(ids[-1],'front')]:
            key = (q.source_frame,int(track))
            if key not in index.index:
                offsets.append(np.nan)
                continue
            row = index.loc[key]
            offsets.append(scale * consensus(row.chord,row[side]))
        rear = q.tail_m-offsets[0]
        front = q.head_m+offsets[1]
        note = 'estimated'
        if not np.isfinite(rear+front):
            note = 'missing or conflicting edges'
        elif rear<0 or front>scale*distance(line)[-1]:
            note = 'outside lane coverage'
        accepted = note=='estimated'
        record = dict(model=q.model,source_frame=q.source_frame,lane=q.lane,ids=q.ids,
                      centres_m=q.span_m,status=note,rear_m=rear if accepted else np.nan,
                      front_m=front if accepted else np.nan,visible_span_m=front-rear if accepted else np.nan)
        records.append(record)
        if accepted and q.model=='road':
            shapes.append(feature('visible outline span', 'LineString',subsection(line,rear,front),**record))
    save_layer('visible-extents',shapes)
    table = pd.DataFrame(records)
    table.to_csv(out/'outlines.csv',index=False,float_format='%.6f')
    print(table.groupby(['model','status']).size().to_string())
    print(table[table.model.eq('road')].nlargest(1,'visible_span_m').to_string(index=False))


def run_road_envelope():
    cv2.setNumThreads(3)
    view = View()
    sizes = body_edges(view,estimates(view))
    print('Available boxes:',len(sizes),'geometric fits:',sizes.length.count())
    evaluate(sizes)
    evaluate(sizes,'hold')
    outline(view,sizes)


# --- road_motion_check ---
# Independent image-motion check for the inferred slow groups. No label fitting.


MOTION_CHECK_PPM = 16


def motion(a, b, centres):
    # Detect features near each vehicle roof. The next detection is not used as a flow seed.
    keys = []
    labels = []
    for track, (x, y) in centres.items():
        x, y = int(round(x)), int(round(y))
        left, top = x-22, y-10
        if left < 0 or top < 0 or x+23 > a.shape[1] or y+11 > a.shape[0]:
            continue
        xy = cv2.goodFeaturesToTrack(a[top:y+11, left:x+23], maxCorners=36,
                                     qualityLevel=.01, minDistance=3, blockSize=5)
        if xy is None:
            continue
        keys.extend(xy.reshape(-1, 2) + [left, top])
        labels.extend([track]*len(xy))
    if not keys:
        return {}
    xy = np.float32(keys).reshape(-1, 1, 2)
    params = dict(winSize=(15,15), maxLevel=3)
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, xy, None, **params)
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(b, a, forward, None, **params)
    delta = (forward - xy).reshape(-1,2)
    good = (np.linalg.norm((reverse - xy).reshape(-1,2), axis=1) < 1) & (ok.ravel() == 1) & (back.ravel() == 1)
    result = {}
    labels = np.array(labels)
    for track in centres:
        d = delta[good & (labels == track)]
        if len(d) < 4:
            continue
        agree = np.linalg.norm(d-np.median(d, axis=0), axis=1) < 1
        if agree.sum() >= 4 and agree.mean() > .5:
            dx, dy = np.median(d[agree], axis=0)
            result[track] = (dx, dy, int(agree.sum()), len(d))
    return result


def extract(k, stride):
    mat, w, h = strip_matrix(MOTION_CHECK_PPM)
    k[['x', 'y']] = transform(mat, en(k[['lon','lat']]))
    mats = stabilization()
    cap = cv2.VideoCapture(str(capfile))
    cap.set(1, int(k.source_frame.min()))
    records = []
    active_links = k.loc[k.lane.notna(), 'link'].unique()
    previous = None
    try:
        for stamp, g in k.groupby('source_frame'):
            if previous is not None:
                if stamp - last != stride:
                    raise ValueError('Input is missing a whole frame')
                for _ in range(stride-1):
                    if not cap.grab():
                        raise IOError(stamp)
            ok, image = cap.read()
            if not ok:
                raise IOError(stamp)
            raw = cv2.warpPerspective(image, mat @ T @ mats[stamp], (w,h))
            frame = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                same = previous[previous.piece.isin(g.piece)]
                centres = {r.track_id: (r.x, r.y) for r in same.itertuples()}
                for track, (dx, dy, n, count) in motion(prior, frame, centres).items():
                    records.append([stamp, track, dx, dy, n, count])
            previous = g[g.queue_type & g.link.isin(active_links)]
            prior, last = frame, stamp
    finally:
        cap.release()
    steps = pd.DataFrame(records, columns=['source_frame','track_id','dx','dy','features','consistent'])
    steps.to_csv(out/'image-steps.csv', index=False, float_format='%.5f')
    return steps


def inspect(k, stride, steps):
    w = int(np.ceil(DWELL_S * FPS / stride))
    d = k.merge(steps, on=['source_frame','track_id'], how='left', validate='1:1')
    d = d.set_index(['source_frame','track_id']).sort_index()
    # Check all newly usable lane speeds, including negatives for the queue detector.
    trailing = []
    usable = k.speed_basis.eq('trailing') & k.lane.notna() & k.queue_type
    for r in k[usable].itertuples():
        segment = d.loc[(slice(r.source_frame-(w-1)*stride,r.source_frame),r.track_id),:]
        image_speed = np.nan
        if len(segment)==w and segment.dx.notna().all() and segment.piece.nunique()==1:
            image_speed = np.hypot(segment.dx.sum(),segment.dy.sum())*FPS*3.6/(MOTION_CHECK_PPM*w*stride)
        trailing.append([r.source_frame,r.track_id,r.speed_kmh,image_speed,r.queue_member])
    checks = pd.DataFrame(trailing, columns='source_frame track_id fitted_kmh optical_kmh queue_member'.split())
    checks.to_csv(out/'trailing-audit.csv',index=False,float_format='%.5f')
    complete = checks.dropna()
    print('Trailing speeds, complete pairs:',len(complete),'of',len(checks))
    print(pd.crosstab(complete.fitted_kmh.le(SLOW_KMH),complete.optical_kmh.le(SLOW_KMH)))
    groups = pd.read_csv(out/'queues.csv')
    scenarios = pd.read_csv(out/'sensitivity.csv').set_index('model')
    # Same lens and orientation before the planar yaw + translation adjustment.
    rows = []
    for r in groups.itertuples():
        scale = scenarios.loc[r.model, 'height_m'] / cal['effective_height_m']
        for member in r.ids.split():
            window = d.loc[(slice(r.source_frame-(w-1)*stride,r.source_frame),int(member)), :]
            good = window.dropna(subset=['dx','dy'])
            speed = np.nan
            if len(good) == w and good.piece.nunique() == 1:
                speed = np.hypot(good.dx.sum(), good.dy.sum()) * scale * FPS * 3.6 / (MOTION_CHECK_PPM * w * stride)
            rows.append(dict(model=r.model, source_frame=r.source_frame, lane=r.lane, ids=r.ids,
                    track_id=member, flow_steps=len(good), required=w, optical_kmh=speed))
    audit = pd.DataFrame(rows)
    audit.to_csv(out/'image-checks.csv', index=False, float_format='%.4f')
    grouped = audit.groupby(['model','source_frame','lane','ids']).optical_kmh.agg(['size','count','max']).reset_index()
    grouped['image_check'] = np.select([grouped['max'].gt(SLOW_KMH),grouped['size'].eq(grouped['count'])],
                                       ['above threshold','consistent'], 'incomplete')
    grouped.to_csv(out/'group-checks.csv', index=False, float_format='%.4f')
    print(pd.crosstab(grouped.model, grouped.image_check))
    print('Maximum measured speed in a nominal slow group:',grouped[grouped.model.eq('road')]['max'].max())
    refs = pd.read_csv(out/'audit-new.csv')
    err = []
    for r in refs.dropna(subset='track_id').itertuples():
        win = d.loc[(slice(r.source_frame-36+stride, r.source_frame+30),int(r.track_id)), :]
        if win.dx.count() == 66 // stride and win.piece.nunique() == 1:
            err.append((r.source_frame, int(r.track_id), r.observed_dx, win.dx.sum(), r.measured_dx))
    marks = pd.DataFrame(err,columns=['source_frame','track_id','observed_dx','flow_dx','tracked_dx'])
    marks.to_csv(out/'image-marks.csv', index=False, float_format='%.3f')
    print('Full marks with flow:',len(marks))
    for m in ['flow_dx','tracked_dx']:
        if len(marks):
            print(m,'abs px',np.percentile(abs(marks[m]-marks.observed_dx),[50,90,100]))


def run_road_motion_check():
    cv2.setNumThreads(3)
    data = pd.read_csv(out/'positions.csv')
    eligible = pd.read_csv(src/'tracks.csv')[['source_frame','track_id','queue_type']]
    data = data.merge(eligible, on=['source_frame','track_id'], validate='1:1')
    step = int(data.groupby('piece').source_frame.diff().mode().iloc[0])
    inspect(data, step, extract(data, step))


# --- road_video ---
# Render the local replay from the CSV and GeoJSON deliverables, not hidden state.


TOP = 88
BAR = 66
FOOT = 52
HEIGHT = TOP + VIDEO_H + BAR + STRIP + FOOT


def base_map(view):
    layer = cv2.imread(str(out/'crossing-base.png'), 0)
    if layer is None:
        raise FileNotFoundError('Run road_runs.py road_review first')
    canvas = np.full((VIDEO_H,W,3), BG, np.uint8)
    canvas = cv2.addWeighted(canvas,1.,cv2.cvtColor(layer,cv2.COLOR_GRAY2BGR),.25,0)
    for _,_,spine in pair+[side]:
        line(canvas, pixels(view.map,spine), (123,127,115),2,False)
    for props,xy in view.features:
        if props['role']=='desire line' and props['counted']:
            p = pixels(view.map,xy)
            color = TURNS[props['movement']]
            faint = tuple(int(c*.65) for c in color)
            line(canvas,p,faint,3,False)
            j = np.where(np.linalg.norm(p-p[-1],axis=1)>21)[0]
            if len(j):
                cv2.arrowedLine(canvas,p[j[-1]],p[-1],faint,3,16,tipLength=.5)
    arrow = view.map[:2,1] / np.linalg.norm(view.map[:2,1])
    origin = np.array([38,40])
    cv2.arrowedLine(canvas,origin,tuple(np.int32(origin+arrow*35)),INK,2,16,tipLength=.32)
    metre = np.linalg.norm(view.map[:2,1])
    cv2.line(canvas,(W-135,VIDEO_H-30),(W-135+round(10*metre),VIDEO_H-30),INK,3,16)
    titles(canvas,[text(*np.int32(origin+arrow*54),'N',19,INK,'mm',True),
                   text(W-82,VIDEO_H-54,'10 m est.',17,INK,'mm')])
    return canvas


def panel(view, stamp, raw, base):
    sheet = np.full((HEIGHT,2*W,3),BG,np.uint8)
    source, mapview = sheet[TOP:TOP+VIDEO_H,:W],sheet[TOP:TOP+VIDEO_H,W:]
    source[:] = cv2.warpPerspective(raw, view.cam @ view.mats[stamp],(W,VIDEO_H))
    mapview[:] = base
    # Trails use the same geodetic samples on the map and the registered footage.
    for e in view.cross(stamp).itertuples():
        g = view.tracks
        points = g[g.path_id.eq(e.path_id) & g.source_frame.between(
            max(e.first_frame,stamp-10*view.stride),stamp)][['east','north']].to_numpy()
        color = TURNS[e.movement]
        for surface, mat in [(source,view.cam @ np.linalg.inv(T)), (mapview,view.map)]:
            p = pixels(mat,points)
            if len(p)>1:
                line(surface,p,color,2)
            cv2.circle(surface,p[-1],7,DARK,-1,16)
            cv2.circle(surface,p[-1],5,color,-1,16)
    band = view.strip_view(stamp,raw)
    selected = view.decorate(band,stamp,'road')
    sheet[TOP+VIDEO_H+BAR:TOP+VIDEO_H+BAR+STRIP] = band
    t = (stamp-view.frames[0])/FPS
    completed = view.moves[view.moves.last_frame.le(stamp)].movement
    labels = [
        text(26,27,'BANER ROAD     /     INTERSECTION',20,INK,bold=True),
        text(26,61,'Observed crossings',22,LIGHT),
        text(W-28,44,f'{t:04.1f} s     /     {view.duration:.0f} s',25,INK,'rm',True),
        text(W+25,27,'ROAD MAP    /    COMPLETED CROSSINGS',20,INK,bold=True),
        text(W+25,61,'Through  '+str(completed.eq('through').sum()),23,TURNS['through'],bold=True),
        text(W+219,61,'Left  '+str(completed.eq('left').sum()),23,TURNS['left'],bold=True),
        text(W+355,61,'Right  '+str(completed.eq('right').sum()),23,TURNS['right'],bold=True),
        text(2*W-25,61,f'{view.route_count} observed routes',20,LIGHT,'rm')]
    y = TOP+VIDEO_H+BAR//2
    labels.append(text(26,y,f'{view.link_name} INBOUND',21,INK,bold=True))
    for x, lane in [(243,'outer'),(560,'median')]:
        r = view.counts.loc[stamp,lane]
        labels.append(text(x,y,lane.title()+'   '+str(int(r.centres))+' centres',23,LANES[lane],bold=True))
    status = 'No slow group' if not len(selected) else 'Slow traffic   /   centre-to-centre'
    if selected.trailing_ids.notna().any():
        status = 'Slow traffic   /   includes a trailing speed estimate'
    labels.append(text(2*W-26,y,status,23,GOLD if len(selected) else LIGHT,'rm',True))
    labels.extend([text(26,HEIGHT-28,f"Experimental height: {view.scale['road']:.1f} m    /    Lane dots show assigned centres only",19,LIGHT),
                   text(2*W-26,HEIGHT-28,'Roads: OpenStreetMap contributors',18,LIGHT,'rm')])
    titles(sheet,labels)
    cv2.line(sheet,(0,HEIGHT-3),(int(2*W*(t+view.stride/FPS)/view.duration),HEIGHT-3),TURNS['through'],4,16)
    return sheet


def video_compare(view, stamp, raw):
    models = [('relative','Relative height'), ('road','Road fit'), ('terrain','Terrain assumption')]
    sheet = np.full((3*(STRIP+56)+64,W*2,3),BG,np.uint8)
    strip = view.strip_view(stamp,raw)
    labels = []
    for j,(model, name) in enumerate(models):
        y = (STRIP+56)*j
        part = strip.copy()
        selection = view.decorate(part, stamp, model, False)
        sheet[y+56:y+56+STRIP] = part
        desc = 'No slow group'
        if len(selection):
            desc = 'Longest span   /   ' + str(int(selection.loc[selection.span_m.idxmax()].vehicles))
            desc += f' vehicles     {selection.span_m.max():.1f} m'
        labels.append(text(25,y+27,f'{name}    /    {view.scale[model]:.1f} m',26,INK,bold=True))
        labels.append(text(2*W-25,y+27,desc,24,GOLD if len(selection) else LIGHT,'rm',True))
    y = sheet.shape[0]-34
    labels.extend([text(25,y,'Same video, different scale    /    Centre spans, not bumper-to-bumper lengths',22,LIGHT),
                   text(2*W-25,y, f'Frame  {stamp}',22,INK,'rm',True)])
    titles(sheet,labels)
    return sheet


def render(preview):
    view = View()
    base = base_map(view)
    count = view.groups.query("model == 'road'").groupby('source_frame').size()
    peak = view.groups.loc[view.groups.groupby('model').span_m.idxmax()]
    sample_frames = [view.frames[i] for i in (0,30,64,85,149)] + [count.idxmax(), *peak.source_frame]
    selected = sorted(set(sample_frames)) if preview else view.frames
    focus = int(peak[peak.model=='road'].source_frame.iloc[0])
    window = [f for f in view.frames if -5*FPS <= f-focus <= 4*FPS]
    streams = {}
    if not preview:
        for name in ('l4-replay','l4-heights'):
            if (out/f'{name}.mp4').exists():
                raise FileExistsError(name)
    try:
        for stamp, raw in images(selected):
            sheets = {'l4-replay':panel(view,stamp,raw,base)}
            if stamp in window:
                sheets['l4-heights'] = video_compare(view, stamp,raw)
            for name, frame in sheets.items():
                if preview:
                    if not cv2.imwrite(str(out/f'{name}-{stamp}.jpg'),frame):
                        raise IOError(stamp)
                else:
                    if name not in streams:
                        streams[name] = movie(out/f'{name}.mp4',frame.shape[1],frame.shape[0],view.stride)
                    streams[name].stdin.write(frame.tobytes())
    finally:
        for stream in streams.values():
            stream.stdin.close()
        codes = [s.wait() for s in streams.values()]
        if any(codes):
            raise IOError(codes)
    print('Source samples:',len(selected),'height comparison frames:',len(window),'preview:',preview)


def run_road_video():
    cv2.setNumThreads(3)
    render('--preview' in sys.argv)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "road_flow": run_road_flow,
        "road_envelope": run_road_envelope,
        "road_motion_check": run_road_motion_check,
        "road_video": run_road_video,
    })
