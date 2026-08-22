"""Independent image-motion check for the inferred slow groups. No label fitting."""
from road_metrics import FPS, SLOW_KMH, DWELL_S
from road_strips import (np, cv2, pd, capfile, cal, T, out, en, strip_matrix, transform,
                         stabilization, src)

PPM = 16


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
    mat, w, h = strip_matrix(PPM)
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
            image_speed = np.hypot(segment.dx.sum(),segment.dy.sum())*FPS*3.6/(PPM*w*stride)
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
                speed = np.hypot(good.dx.sum(), good.dy.sum()) * scale * FPS * 3.6 / (PPM * w * stride)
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


if __name__ == '__main__':
    cv2.setNumThreads(3)
    data = pd.read_csv(out/'positions.csv')
    eligible = pd.read_csv(src/'tracks.csv')[['source_frame','track_id','queue_type']]
    data = data.merge(eligible, on=['source_frame','track_id'], validate='1:1')
    step = int(data.groupby('piece').source_frame.diff().mode().iloc[0])
    inspect(data, step, extract(data, step))
