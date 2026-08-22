"""Secondary visible-body extent, independent of movement / queue decisions."""
from road_draw import View, cv2, images
from road_ends_view import CX, CY, PPM, ends, mat
from road_strips import (np, pd, out, src, repo, root, T, ll, json, transform)
from road_metrics import subsection, distance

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
    from road_flow import feature, save_layer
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


if __name__ == '__main__':
    cv2.setNumThreads(3)
    view = View()
    sizes = body_edges(view,estimates(view))
    print('Available boxes:',len(sizes),'geometric fits:',sizes.length.count())
    evaluate(sizes)
    evaluate(sizes,'hold')
    outline(view,sizes)
