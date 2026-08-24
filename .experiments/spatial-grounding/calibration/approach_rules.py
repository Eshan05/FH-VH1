"""Approach rules. See README.md for study names."""

from approach_views import np, pd, base, interp, FIND, WINDOWS, FPS, S, T, en, transform, matrices, PULSE, REPLAY, lanes, PPM, stabilization, out, cv2, W, H, images, sheet, links, save, observations, BG, INK, titles, text, cal
from road_metrics import station, BOUNDARY_FRACTION
from pathlib import Path
import sys
import json
from road_base import GOLD

# --- approach_modes ---
# Separate two-stream evidence from an equal-width, geometric side of road.


BANDWIDTH = .07
GRID = np.linspace(.05, .95, 91)
BAND_GUARD = .08
EDGE = .05


def faces():
    p = pd.read_csv(base/'surface-probes.csv')
    for (link, part), face in p[p.covered].groupby(['link','segment']):
        if len(face) >= 3:
            yield link, part, face.sort_values('x')


def sample(k, face, edge='edge_y'):
    near = interp(face[['x','median_y']].values,k.x)
    far = interp(face[['x',edge]].values,k.x)
    return (k.y-near)/(far-near)


def active(k):
    car = k[k.kind.eq('car')].length.median()
    d = k[(k.confidence >= .5)&~k.kind.eq('motorcycle')
          &(k.length>=.65*car)&(k.length>1.2*k.width)].copy()
    # A car stopped at a light or in a parking strip should not build a mode.
    # Reject nearby repeats on either side in time, not all dark/white objects.
    prev = np.zeros(len(d),bool)
    pt = d[['x','y']].to_numpy()
    frame = d.source_frame.to_numpy()
    for f in np.unique(frame):
        now = frame==f
        adjacent = (frame!=f)&(np.abs(frame-f)<3*FPS)
        delta = pt[now,None,:]-pt[None,adjacent,:]
        prev[now] = np.any((delta**2).sum(axis=2) < (.22*car)**2,axis=1)
    return d[~prev].copy()


def density(r, bw):
    return np.exp(-.5*((GRID[:,None]-np.asarray(r))/bw)**2).sum(axis=1)


def modes(r, bw=BANDWIDTH):
    z = density(r,bw)
    peaks = np.flatnonzero((z[1:-1]>z[:-2]) & (z[1:-1]>z[2:]))+1
    peaks = peaks[np.argsort(-z[peaks])]
    result = dict(n=len(r), peaks=len(peaks), low=np.nan, high=np.nan, split=np.nan,
                  valley=np.nan, support=False)
    if len(peaks)<2:
        return result
    i,j = sorted(peaks[:2])
    low, high = GRID[[i,j]]
    split = (low+high)/2
    valley = z[i:j+1].min()/min(z[i],z[j])
    third = len(peaks)>2 and z[peaks[2]]>.5*min(z[i],z[j])
    enough = len(r)>=40 and .2<=np.mean(np.asarray(r)<split)<=.8
    return dict(n=len(r),peaks=len(peaks),low=low,high=high,split=split,valley=valley,
                support=bool(enough and not third and high-low>=.28 and valley<=.8))


def trials(d):
    yield 'all', d.r, BANDWIDTH
    for bw in (.055, .085, .10):
        yield f'bandwidth-{bw}', d.r, bw
    for name, subset in [('early',d.window<len(WINDOWS)//2),('west',d.axial<.5)]:
        yield name, d.r[subset], BANDWIDTH
        yield {'early':'late','west':'east'}[name], d.r[~subset], BANDWIDTH
    for i in range(len(WINDOWS)):
        yield f'without-{i}', d.r[d.window!=i], BANDWIDTH
    yield 'unmasked', d.unmasked, BANDWIDTH


def main():
    k = pd.read_csv(base/'occupancy.csv')
    if set(k.source_frame)!=set(FIND):
        raise ValueError('Cross-sectional samples differ from planned time windows')
    d = active(k)
    d['window'] = -1
    for i,(start,end) in enumerate(WINDOWS):
        d.loc[(d.source_frame/FPS).between(start-.1,end), 'window'] = i
    rows, tests, studies = [], [], []
    for key,seg,face in faces():
        f = d.copy()
        f['link'], f['segment'] = key,seg
        f['r'] = sample(f,face)
        f['unmasked'] = sample(f,face,'unmasked_y')
        f['axial'] = (f.x-face.x.min()) / (face.x.max()-face.x.min())
        f = f[f.r.between(EDGE,1-EDGE)]
        rows.append(f)
    k = pd.concat(rows)
    if not k.index.is_unique:
        raise ValueError('Overlapping road regions')
    k.to_csv(base/'sampled-centres.csv',index=False,float_format='%.5f')
    for key,f in k.groupby('link'):
        for name,r,bw in trials(f):
            tests.append(dict(link=key,subset=name,bandwidth=bw,**modes(r,bw)))
        checks = pd.DataFrame([row for row in tests if row['link']==key])
        pooled = modes(f.r)
        # A split needs to survive temporal and spatial halves and smoothing,
        # not merely appear in the aggregated profile.
        held = checks[checks.subset.isin(['all','early','late','west','east','bandwidth-0.085','unmasked'])]
        stable = held.support.all() and (held.split-pooled['split']).abs().max() <= BAND_GUARD
        leave = checks[checks.subset.str.startswith('without-')]
        studies.append(dict(link=key,**pooled,supported=bool(stable),
                            without_pass=int(leave.support.sum()),split_min=leave.split.min(),
                            split_max=leave.split.max()))
    result = pd.DataFrame(studies)
    result.to_csv(base/'modes.csv',index=False,float_format='%.5f')
    pd.DataFrame(tests).to_csv(base/'mode-checks.csv',index=False,float_format='%.5f')
    print(result.round(3).to_string(index=False))


def run_approach_modes():
    main()


# --- approach_assign ---
# Transfer pavement and stream estimates to the existing tracks. Never change lane IDs.


def replay():
    k = pd.read_csv(REPLAY)
    k[['x','y']] = transform(S,en(k[['lon','lat']]))
    k['clip'] = 'replay'
    return k


def earlier(use_riders=False):
    k = pd.read_csv(PULSE)
    if use_riders:
        r = pd.read_csv(base/'pulse-riders.csv').rename(columns={
            'frame':'source_frame','x':'center_x','y':'center_y'})
        r['class_name'] = 'motorcycle'
        r['track_id'] = 10000+r.id
        if k.track_id.max()>=10000:
            raise ValueError('Rider IDs overlap original tracks')
        k = pd.concat([k[~k.class_name.eq('motorcycle')],r],ignore_index=True)
    mats = matrices()
    for f, g in k.groupby('source_frame'):
        k.loc[g.index,['x','y']] = transform(S @ T @ mats[f],g[['center_x','center_y']])
    k = k[['source_frame','track_id','class_name','x','y']].copy()
    k['link'] = ''
    for name, _, p in faces():
        r = sample(k,p)
        hit = r.between(0,1)
        if k.link[hit].ne('').any():
            raise ValueError('Overlapping carriageways')
        k.loc[hit,'link'] = name
    k['clip'] = 'earlier'
    return k


def classify(r, split, guard=BAND_GUARD):
    good = (r>=EDGE)&(r<=1-EDGE)
    return np.select([good & (r<split-guard),good & (r>split+guard)],['median','outer'],'')


def paint_link(k):
    local = k.loc[k.lane.notna(),'link'].unique()
    if len(local)!=1:
        raise ValueError('Expected a single previously measured section')
    return local[0]


def directed(g, sign, width):
    # A short, static or turning patch near the edge does not establish a link.
    dx = np.diff(g.x)*sign
    dy = g.y.iloc[-1]-g.y.iloc[0]
    return ((g.source_frame.iloc[-1]-g.source_frame.iloc[0])/FPS>=.6 and
            dx.sum()>=width/2 and np.all(dx>0) and abs(dy)<dx.sum()/3)


def recover(k):
    """Only reconsider outside observations where the measured road is wider."""
    k['original_state'] = k.state
    k['link_basis'] = np.where(k.link.notna(),'prior','')
    step = int(k.groupby('piece').source_frame.diff().mode().iloc[0])
    choices, fields = [],'link approach travel direction gate_course_deg osm_way'.split()
    for name,segment,p in faces():
        r, alt = sample(k,p),sample(k,p,'unmasked_y')
        eligible = k.state.eq('outside') & k.link.isna() & r.between(EDGE,1-EDGE) & alt.between(EDGE,1-EDGE)
        if not eligible.any():
            continue
        meta = k.loc[k.link.eq(name),fields].drop_duplicates()
        if len(meta)!=1:
            raise ValueError('Inconsistent link metadata')
        sign = 1 if meta.direction.iloc[0]=='E' else -1
        width = float(np.median(np.abs(p.edge_y-p.median_y)))
        d = k[eligible].sort_values(['piece','source_frame'])
        runs = (d.piece.ne(d.piece.shift()) | d.source_frame.diff().ne(step)).cumsum()
        for _,g in d.groupby(runs):
            ok = directed(g,sign,width)
            choices.append([name,segment,g.track_id.iloc[0],g.piece.iloc[0],len(g),
                            g.source_frame.iloc[0],g.source_frame.iloc[-1],
                            (g.x.iloc[-1]-g.x.iloc[0])*sign/PPM,ok])
            if ok:
                for col in fields:
                    k.loc[g.index,col] = meta[col].iloc[0]
                k.loc[g.index,'state'] = 'corridor'
                k.loc[g.index,'link_basis'] = 'surface and motion'
    cols = 'link segment track_id piece rows first last advance_m accepted'.split()
    pd.DataFrame(choices,columns=cols).to_csv(base/'link-review.csv',index=False,float_format='%.3f')


def painted(k, link):
    data = {l:(transform(S,a),transform(S,b)) for l,a,b in lanes()}
    median, stripe = data['median']
    edge = data['outer'][1]
    m = k.link.eq(link)
    g = k[m]
    near, divider, far = (interp(line,g.x) for line in (median,stripe,edge))
    # The existing lane polygons have oblique end caps. Do not extend any
    # boundary beyond its measured x-range merely to calculate an offset.
    k.loc[m,'u'] = (g.y-near)/(far-near)
    k.loc[m,'delta'] = (g.y-divider)/(far-near)
    k.loc[m,'basis'] = 'paint'
    k.loc[m,'map_part'] = 1
    k.loc[m,'section_m'] = station(g[['x','y']].to_numpy(),stripe[np.argsort(stripe[:,0])])/PPM
    k.loc[m,'where'] = g.lane.fillna('')
    k.loc[m,'reason'] = np.select([g.lane.notna(), g.candidate_lane.notna()],
                                   ['assigned','margin'], 'off measured lanes')
    # A crossing can temporarily have no lane but must cross a real interior stripe.
    k.loc[m,'interior'] = g.candidate_lane.notna() & np.isfinite(k.loc[m,'delta'])


def assign(k, confirmed):
    mode = pd.read_csv(base/'modes.csv').set_index('link')
    paint = pd.read_csv(base/'paint.csv').set_index('link').supported
    if not paint.get(confirmed,False):
        raise ValueError('Paint control did not reproduce; review prior layers')
    k['basis'],k['reason'] = '', 'off main links'
    k['map_part'],k['interior'] = 0,False
    k['u'],k['delta'],k['section_m'] = np.nan,np.nan,np.nan
    for name in ('where','geometric','occupancy','side','stream'):
        k[name] = ''
    for name,seg,p in faces():
        if name==confirmed:
            continue
        region = k.link.eq(name)
        strong = mode.loc[name,'supported']
        k.loc[region,'basis'] = 'streams' if strong else 'geometry'
        k.loc[region & k.map_part.eq(0),'reason'] = 'outside section'
        g = k[region & k.x.between(p.x.min(),p.x.max())]
        if not len(g):
            continue
        r, alt = sample(g,p),sample(g,p,'unmasked_y')
        middle = (p.median_y+p.edge_y)/2
        direction = 1 if name.endswith('-E') else -1
        axis = np.column_stack([p.x,middle])[::direction]
        s = station(g[['x','y']].to_numpy(),axis)/PPM
        width = np.interp(g.x,p.x,np.abs(p.edge_y-p.median_y))
        cap = np.minimum(g.x-p.x.min(),p.x.max()-g.x) < EDGE*width
        f = mode.loc[name,'split']
        split = f if strong else .5
        equal, proposed = classify(r,.5), classify(r,f)
        alt_side = classify(alt,.5)
        selected = classify(r,split)
        wrong = (g.motion.ne('uncertain') & g.motion.ne(g.direction)).to_numpy() if 'motion' in g else np.zeros(len(g),bool)
        clear = r.between(EDGE,1-EDGE)&alt.between(EDGE,1-EDGE)
        reason = np.select([wrong,cap,~clear,selected=='',(equal!=selected)|(alt_side!=selected)],
                           ['opposite motion','end','road edge','margin','edge sensitivity'],'assigned')
        chosen = np.where(reason=='assigned',selected,'')
        k.loc[g.index,'map_part'] = seg
        k.loc[g.index,'u'] = r
        k.loc[g.index,'delta'] = r-split
        k.loc[g.index,'section_m'] = s
        k.loc[g.index,'interior'] = clear & ~cap & ~wrong
        k.loc[g.index,'reason'] = reason
        k.loc[g.index,'geometric'] = np.where(wrong|cap,'',equal)
        k.loc[g.index,'occupancy'] = np.where(wrong|cap,'',proposed)
        k.loc[g.index,'side'] = chosen
        if strong:
            k.loc[g.index,'stream'] = chosen
        k.loc[g.index,'where'] = chosen
    if 'lane' in k:
        painted(k,confirmed)
    return k


def assign_main():
    from approach_rules import apply_cap, review
    k = replay()
    link = paint_link(k)
    recover(k)
    assign(k,link)
    apply_cap(k)
    review(k)
    k['osm_way'] = k.osm_way.astype('Int64')
    k.to_csv(base/'positions.csv',index=False,float_format='%.8f')
    hold = assign(earlier(),link)
    hold.to_csv(base/'earlier.csv',index=False,float_format='%.6f')
    riders = assign(earlier(True),link)
    riders.to_csv(base/'earlier-riders.csv',index=False,float_format='%.6f')
    for _,data in k[k.basis.ne('')].groupby(['link','basis']):
        print(data.link.iloc[0],data.basis.iloc[0],len(data),data['where'].value_counts().to_dict(),
              data.reason.value_counts().to_dict())
    print('Original painted labels preserved:',k.lane.notna().sum())
    print('Earlier transfer',hold[hold.side.ne('')].groupby(['link','side']).size().to_dict())
    print('Rider transfer',riders[riders.side.ne('')].groupby(['link','side']).size().to_dict())


def run_approach_assign():
    assign_main()


# --- approach_audit ---
# A geometry-only check is not an end-to-end observation. Keep both denominators.


TOL = PPM  # rectified image centre tolerance, not a world accuracy claim


def match(marks, tracks, limit=TOL):
    m = marks.copy()
    m['match'] = -1
    m['error_px'] = np.nan
    for f,g in marks.groupby('source_frame'):
        q = tracks[tracks.source_frame.eq(f)]
        if q.empty:
            continue
        d = np.linalg.norm(g[['x','y']].values[:,None]-q[['x','y']].values[None,:],axis=2)
        taken, used = set(),set()
        for pos in np.argsort(d,axis=None):
            i,j = np.unravel_index(pos,d.shape)
            if d[i,j]>limit:
                break
            if i not in taken and j not in used:
                m.loc[g.index[i],['match','error_px']] = [q.index[j],d[i,j]]
                taken.add(i)
                used.add(j)
    return m


def compare(marks, tracks, label, limit=TOL):
    m = match(marks,tracks,limit)
    r = tracks.reindex(m.match).reset_index(drop=True)
    m = m.reset_index(drop=True)
    m['set'] = label
    m['track_id'] = r.track_id.astype('Int64')
    m['why'] = r.reason.fillna('no observation')
    m['observed_link'] = r.link
    m['measured_u'] = r.u
    for field in ('geometric','occupancy','side','side_hint'):
        if field not in r:
            continue
        m[field] = r[field].fillna('').str.replace('-side','',regex=False)
        valid = m[field].isin(['median','outer'])
        m[field+'_result'] = np.select([
            m.match.eq(-1),~valid,r.link.ne(m.expected_link),m.mark.eq('?'),m.mark.eq('p'),
            m[field].str[0].eq(m.mark)],
            ['missing','withheld','wrong link','ambiguous pick','parked pick','agree'],'opposite')
    return m.drop(columns='match')


def stripe_check(confirmed):
    # Compare the lateral shapes to an independently fitted dashed split.
    mode = pd.read_csv(base/'modes.csv').set_index('link')
    stripe, = [transform(S,b) for lane,a,b in lanes() if lane=='median']
    rs = []
    for name,_,face in faces():
        if name!=confirmed:
            continue
        q = pd.DataFrame(stripe,columns=['x','y'])
        q['r'] = sample(q,face)
        w = interp(face[['x','edge_y']].values,q.x)-interp(face[['x','median_y']].values,q.x)
        for model, split in [('half',.5),('modes',mode.loc[name,'split'])]:
            q[model+'_px'] = (q.r-split)*w
        rs.append(q.dropna())
    result = pd.concat(rs)
    result.to_csv(base/'control-stripe.csv',index=False,float_format='%.5f')
    print('Control median error (px)',result[['half_px','modes_px']].abs().median().round(2).to_dict())


def old_marks(k):
    p = pd.read_csv(out.parent/'margin-flow/positions.csv')
    p = p[p.expected.isin(['median-side','outer-side'])].copy()
    p[['x','y']] = p[['x','y']].astype(float)
    mats = stabilization()
    for stamp,g in p.groupby('frame'):
        p.loc[g.index,['x','y']] = transform(S@T@mats[stamp],g[['x','y']]*3)
    p = p.rename(columns={'frame':'source_frame'})
    p = match(p,k)
    rows = k.reindex(p.match)
    p['new_side'] = rows.side.to_numpy()
    p['new_id'] = rows.track_id.to_numpy()
    p['new_link'] = rows.link.to_numpy()
    p['new_reason'] = rows.reason.to_numpy()
    p.to_csv(base/'earlier-review.csv',index=False,float_format='%.3f')


def trace_missing(result):
    # Detector proposals are not tracks and are never scored as matches.
    mats = matrices()
    misses = result[result['set'].eq('riders') & result.mark.isin(['o','m'])
                    & result.side_result.eq('missing')].copy()
    for r in misses.itertuples():
        f = r.source_frame
        d = np.load(base/f'pulse-inputs/{f}.npy')
        xy = transform(S@T@mats[f],(d[:,:2]+d[:,2:4])/2)
        delta = np.linalg.norm(xy-[r.x,r.y],axis=1)
        good = np.isin(d[:,5],[2,4,5,6,7]) & (delta<=TOL)
        if good.any():
            misses.loc[r.Index,'closest_px'] = delta[good].min()
            misses.loc[r.Index,'proposals'] = int(good.sum())
            misses.loc[r.Index,'peak_confidence'] = d[good,4].max()
    misses[['label_id','source_frame','x','y','expected_link','closest_px','proposals','peak_confidence']].to_csv(
        base/'missing-inputs.csv',index=False,float_format='%.3f')


def audit():
    marks = pd.read_csv(Path(__file__).with_name('approach_marks.csv'))
    marks['y'] = marks.sheet_y-36
    marks['label_id'] = marks.index+1
    k = pd.read_csv(base/'positions.csv',low_memory=False)
    e = pd.read_csv(base/'earlier.csv')
    riders = pd.read_csv(base/'earlier-riders.csv')
    confirmed = paint_link(k)
    stripe_check(confirmed)
    old_marks(k)
    sets = []
    for label,tracks in [('replay',k),('earlier',e),('riders',riders)]:
        g = marks[marks.source_frame.isin(tracks.source_frame)].copy()
        sets.append(compare(g,tracks,label))
    # Give the geometry just the pick location and the manually identified link.
    # This isolates dead bands, end caps and occlusion from missing detections.
    raw = marks[['x','y','source_frame','label_id','expected_link']].rename(
        columns={'label_id':'track_id','expected_link':'link'})
    sets.append(compare(marks,assign(raw,confirmed),'manual centre'))
    result = pd.concat(sets,ignore_index=True)
    trace_missing(result)
    result.to_csv(base/'inspection.csv',index=False,float_format='%.4f')
    rows = []
    for label,g in result[result.mark.isin(['m','o'])].groupby('set',sort=False):
        for method in ['side_hint','geometric','occupancy','side']:
            counts = g[method+'_result'].value_counts()
            if not counts.empty:
                rows.append([label, method, len(g),*[counts.get(s,0) for s in (
                    'agree','opposite','wrong link','withheld','missing')]])
    tab = pd.DataFrame(rows,columns='set method picks agree opposite wrong_link withheld missing'.split())
    tab.to_csv(base/'method-audit.csv',index=False)
    print(tab.to_string(index=False))
    print('Disputes:',result[result.side_result.isin(['wrong link','opposite','parked pick'])][
        ['label_id','set','source_frame','x','expected_link','track_id','mark','side','measured_u']].to_string(index=False)[:600])


def run_approach_audit():
    audit()


# --- approach_hold ---
# Freeze the geometry; test a separate earlier tracker on the same cached boxes.


HERE = Path(__file__).parent
PREVIOUS = HERE/'approach_marks.csv'
FRESH = HERE/'approach_fresh.csv'


def select():
    # Near the midpoints between previous samples; no detection-dependent choices.
    frames = []
    for source,idx in [(PULSE,[1,16,33,48]),(REPLAY,[24,74,124])]:
        pool = sorted(pd.read_csv(source).source_frame.unique())
        frames.extend(pool[i] for i in idx)
    if set(frames) & set(pd.read_csv(PREVIOUS).source_frame):
        raise ValueError('Repeated test image')
    return frames


def panels():
    mats = {**matrices(),**stabilization()}
    for f,raw in images(select()):
        sheet(cv2.warpPerspective(raw,S@T@mats[f],(W,H)),f)
        print(f,flush=True)


def candidates(d):
    # One location with alternative class logits is not multiple vehicles.
    b = d[np.isin(d[:,5],[2,4,5,6,7])]
    b = b[np.argsort(-b[:,4],kind='stable')]
    b = b[np.unique(b[:,:4],axis=0,return_index=True)[1]]
    return np.column_stack([(b[:,:2]+b[:,2:4])/2,b[:,4]])


def moving_bodies(raw,mats):
    sys.path.insert(0,str(base.parent))
    from motion_rule import link
    stamps = sorted(raw)
    t = link(raw).rename(columns={'frame':'source_frame','id':'track_id'})
    if t.track_id.max()>=10000 or t.duplicated(['track_id','source_frame']).any():
        raise ValueError('Track ID collision')
    stride = int(np.diff(stamps).min())
    if not t.groupby('track_id').source_frame.diff().dropna().eq(stride).all():
        raise ValueError('Unexpected temporal gap')
    for f,g in t.groupby('source_frame'):
        t.loc[g.index,['x','y']] = transform(S@T@mats[f],g[['x','y']])
    t['class_name'] = 'vehicle candidate'
    t['link'] = ''
    t['forward'] = False
    for name,part,p in faces():
        eligible = sample(t,p).between(0,1)
        if t.loc[eligible,'link'].ne('').any():
            raise ValueError('Multiple links')
        t.loc[eligible,'link'] = name
        q = t[eligible].sort_values(['track_id','source_frame'])
        cuts = (q.track_id.ne(q.track_id.shift()) | q.source_frame.diff().ne(stride)).cumsum()
        sign = 1 if name.endswith('-E') else -1
        width = np.median(np.abs(p.edge_y-p.median_y))
        for _,g in q.groupby(cuts):
            t.loc[g.index,'forward'] = directed(g,sign,width)
    return t


def vehicle_motion():
    stamps = sorted(pd.read_csv(PULSE).source_frame.unique())
    raw = {f:candidates(np.load(base/f'pulse-inputs/{f}.npy')) for f in stamps}
    t = moving_bodies(raw,matrices())
    t.to_csv(base/'potential-bodies.csv',index=False,float_format='%.6f')
    # Replace the whole non-rider layer in this alternative. Never append
    # fragments to official IDs or join the two tracker outputs to boost recall.
    riders = pd.read_csv(base/'earlier-riders.csv')
    both = pd.concat([t[t.forward],riders[riders.class_name.eq('motorcycle')]],ignore_index=True)
    fields = 'source_frame track_id class_name x y link'.split()
    both = both[fields].copy()
    both['clip'] = 'earlier'
    confirmed = paint_link(pd.read_csv(REPLAY))
    alt = assign(both,confirmed)
    alt.to_csv(base/'earlier-motion.csv',index=False,float_format='%.6f')
    print('Unique proposals / retained observations / with sustained direction:',
          sum(map(len,raw.values())),len(t),int(t.forward.sum()))


def inspect():
    motion = pd.read_csv(base/'earlier-motion.csv')
    data = {'replay':pd.read_csv(base/'positions.csv',low_memory=False),
            'earlier':pd.read_csv(base/'earlier.csv'),
            'riders':pd.read_csv(base/'earlier-riders.csv'),'motion':motion}
    rows = []
    for cohort,path in [('first',PREVIOUS),('fresh',FRESH)]:
        if not path.is_file():
            continue
        marks = pd.read_csv(path)
        if cohort=='fresh' and set(marks.source_frame)!=set(select()):
            raise ValueError('Incomplete test images')
        marks['y'] = marks.sheet_y-36
        marks['label_id'] = marks.index+1
        for name,k in data.items():
            g = marks[marks.source_frame.isin(k.source_frame)]
            m = compare(g,k,name)
            m['cohort'] = cohort
            rows.append(m)
    results = pd.concat(rows,ignore_index=True)
    results.to_csv(base/'hold-inspection.csv',index=False,float_format='%.4f')
    tab = []
    for (phase,run),q in results.groupby(['cohort','set'],sort=False):
        for field in ('side_hint','geometric','occupancy','side'):
            p = q[q.mark.isin(['m','o'])]
            cnt = p[field+'_result'].value_counts()
            if cnt.empty:
                continue
            tab.append([phase,run,field,len(p),*[cnt.get(v,0) for v in
                        ['agree','opposite','wrong link','withheld','missing']]])
    df = pd.DataFrame(tab,columns='cohort set method picks agree opposite wrong_link withheld missing'.split())
    df.to_csv(base/'hold-audit.csv',index=False)
    print(df[df.method.isin(['side','side_hint'])].to_string(index=False))


def run_approach_hold():
    cv2.setNumThreads(2)
    if '--panels' in sys.argv:
        panels()
    else:
        vehicle_motion()
        inspect()


# --- approach_extension ---
# Test for additional visible dashes beyond an existing painted polygon, not past the roadway.


def obstruction():
    target = base/'persistent-colour.png'
    if target.exists():
        return cv2.imread(str(target),0)>0
    n = np.zeros((H,W),np.uint16)
    for _,im in observations():
        n += np.ptp(im,axis=2)>50
    mask = cv2.dilate(np.uint8(n>.75*len(FIND)),np.ones((7,7),np.uint8))
    save(target,mask*255)
    return mask>0


def rim_votes(views,blocked):
    votes = []
    strength = []
    for g in views:
        high = g-np.maximum(np.roll(g,4,axis=0),np.roll(g,-4,axis=0))
        votes.append((g>140) & (high>13) & ~blocked)
        strength.append(high)
    stable = np.sum(votes,axis=0) > len(views)//2
    return np.where(stable,np.median(strength,axis=0),0)


def anchors(prior,x,votes,width,limit):
    # The existing segment constrains search only. Do not treat the
    # extrapolated line as evidence.
    near = prior[np.argsort(np.abs(prior[:,0]-limit))[:10]]
    pred = np.polyval(np.polyfit(*near.T,1),x)
    reach = round(.18*width)
    yy = np.rint(pred).astype(int)+np.arange(-reach,reach+1)[:,None]
    score = votes[yy,x]
    j = score.argmax(axis=0)
    y = yy[j,np.arange(len(x))]
    ok = score.max(axis=0)>0
    if ok.sum()<6:
        return [], None
    fit = np.polyfit(x[ok],y[ok],1)
    for _ in range(3):
        ok = (score.max(axis=0)>0) & (np.abs(np.polyval(fit,x)-y)<=2)
        if ok.sum()<6:
            return [], None
        fit = np.polyfit(x[ok],y[ok],1)
    chunks = np.split(x[ok],np.flatnonzero(np.diff(x[ok])>6)+1)
    runs = [c for c in chunks if len(c)>=6]
    return [(int(p.min()),int(p.max()),len(p)) for p in runs],fit


def search(name,signal):
    bands = {key:(transform(S,a),transform(S,b)) for key,a,b in lanes()}
    inside,dash = bands['median']
    _,outside = bands['outer']
    prior = np.vstack([inside,dash,outside])
    width = np.median(np.abs((outside-dash)[:,1]))
    axis, = [a for key,a,_ in links() if key==name]
    found,diag = [],[]
    for sign in (-1,1):
        limit = (sign*prior[:,0]).max()*sign
        end = (sign*axis[:,0]).max()*sign
        x = np.arange(np.ceil(min(limit,end)),np.floor(max(limit,end))+1,dtype=int)
        if len(x)<width:
            continue
        mid,c = anchors(dash,x,signal,width,limit)
        rim,r = anchors(outside,x,signal,width,limit)
        diag.append(dict(end=sign,limit=limit,centre=mid,outer=rim))
        if len(mid)<2 or len(rim)<2:
            continue
        last = min(max(sign*v for a,b,_ in runs for v in (a,b)) for runs in (mid,rim))
        if last-sign*limit < width or abs(c[0])>.10 or abs(r[0])>.10:
            continue
        for key,seg,p in faces():
            if key!=name:
                continue
            v = x[(sign*x<=last) & (x>=p.x.min()) & (x<=p.x.max())]
            if len(v)<width:
                continue
            y0 = interp(p[['x','median_y']].values,v)
            y1,y2 = np.polyval(c,v),np.polyval(r,v)
            widths = np.abs(np.r_[y1-y0,y2-y1])
            if (widths.min()<.60*width or widths.max()>1.25*width or
                not np.all((y1-y0)*(y2-y1)>0)):
                continue
            section = pd.DataFrame(dict(x=v,near=y0,split=y1,rim=y2,link=name,
                                        part=2+len(found),end=sign))
            found.append(section)
    columns = 'x near split rim link part end'.split()
    return (pd.concat(found,ignore_index=True) if found else pd.DataFrame(columns=columns)),diag


def contact(section):
    # Unlabelled crops. Only the frame/time and the strip-coordinate rulers
    # are printed, to let a separate inspection judge the centre and side.
    pad = 50
    x0 = (int(section.x.min())-pad)//10*10
    x1 = (int(section.x.max())+pad)//10*10
    low = min(section.near.min(),section.rim.min())
    high = max(section.near.max(),section.rim.max())
    y0 = (int(low)-30)//10*10
    y1 = (int(high)+30)//10*10
    mats = stabilization()
    frames = np.sort(pd.read_csv(out/'positions.csv').source_frame.unique())
    selected = [frames[i] for i in range(4,len(frames),12)]
    tiles = []
    for f,raw in images(selected):
        rect = cv2.warpPerspective(raw,S@T@mats[f],(W,H))
        crop = cv2.resize(rect[y0:y1,x0:x1],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        h,w = crop.shape[:2]
        img = np.full((h+38,w,3),BG,np.uint8)
        img[38:] = crop
        labels = [text(8,18,str(f),18,GOLD)]
        for x in range(x0+50,x1-10,25):
            cx = 2*(x-x0)
            labels.append(text(cx,18,str(x),13,INK,'mm'))
            cv2.line(img,(cx,32),(cx,38),INK,1)
        for y in range(y0+20,y1,20):
            cy = 2*(y-y0)+38
            cv2.line(img,(0,cy),(6,cy),INK,1)
            labels.append(text(9,cy,str(y),14,INK))
        titles(img,labels)
        tiles.append(img)
    n = 3
    sheets = tiles+[np.full_like(tiles[0],BG) for _ in range((-len(tiles))%n)]
    for i in range(0,len(sheets),n*3):
        board = np.vstack([np.hstack(sheets[j:j+n]) for j in range(i,min(i+n*3,len(sheets)),n)])
        save(base/f'cap-{section.part.iloc[0]}-{i//(n*3)}.jpg',board)


def apply_cap(k):
    mask = obstruction()
    cap = pd.read_csv(base/'cap.csv')
    k['extension'] = ''
    for (link,part),p in cap.groupby(['link','part']):
        loc = k.link.eq(link) & k.x.between(p.x.min(),p.x.max())
        g = k[loc]
        if g.lane.notna().any() or g.candidate_lane.notna().any():
            raise ValueError('Paint extension overlaps existing bands')
        if not len(g):
            continue
        a,c,b = [interp(p[['x',col]].values,g.x) for col in ['near','split','rim']]
        u = (g.y-a)/(b-a)
        delta = (g.y-c)/(b-a)
        median = delta<0
        width = np.where(median,np.abs(a-c),np.abs(b-c))
        edge = (u<0)|(u>1)
        shoulder = np.minimum(np.abs(g.y-a),np.abs(g.y-b))<=BOUNDARY_FRACTION*width
        tip = np.minimum(g.x-p.x.min(),p.x.max()-g.x)<=BOUNDARY_FRACTION*width
        border = np.abs(g.y-c)<=BOUNDARY_FRACTION*width
        block = mask[np.rint(g.y).astype(int),np.rint(g.x).astype(int)]
        wrong = g.motion.ne('uncertain') & g.motion.ne(g.direction)
        status = np.select([wrong,edge,block,tip,shoulder,border],
            ['opposite motion','off measured lanes','obstruction','end','road edge','margin'],'assigned')
        s = station(g[['x','y']].values,p[['x','split']].values[::int(p.end.iloc[0])])/PPM
        lane = np.where(status=='assigned',np.where(median,'median','outer'),'')
        k.loc[g.index,'extension'] = lane
        k.loc[g.index,'where'] = lane
        k.loc[g.index,'reason'] = status
        k.loc[g.index,'interior'] = np.isin(status,['assigned','margin'])
        k.loc[g.index,'u'] = u
        k.loc[g.index,'delta'] = delta
        k.loc[g.index,'section_m'] = s
        k.loc[g.index,'basis'] = 'paint end'
        k.loc[g.index,'map_part'] = int(part)
    k['measured_lane'] = k.lane.fillna(k.extension)


def review(k):
    from pathlib import Path
    from approach_rules import match
    marks = pd.read_csv(Path(__file__).with_name('approach_cap_marks.csv'))
    m = match(marks,k)
    q = k.reindex(m.match)
    m['id'] = q.track_id.to_numpy()
    m['lane'] = q.extension.fillna('').to_numpy()
    m['reason'] = q.reason.fillna('missing').to_numpy()
    m['result'] = np.select([m.match.eq(-1),m.lane.eq(''),m.mark.eq('?'),m.lane.eq(m.mark)],
                            ['missing','withheld','ambiguous pick','agree'],'conflict')
    m.drop(columns='match').to_csv(base/'cap-review.csv',index=False,float_format='%.3f')
    print(pd.crosstab(m.mark,m.result))
    print('Conflicts',m[m.result.eq('conflict')].to_string(index=False)[:500])
    print('Newly observed',k[k.extension.ne('')].groupby('extension').agg(
          n=('x','size'), tracks=('track_id','nunique')))


def build():
    k = pd.read_csv(out/'positions.csv')
    name, = k[k.lane.notna()].link.unique()
    v = [cv2.imread(str(base/f'window-{t}.png'),0).astype('float32') for t,_ in WINDOWS]
    mask = obstruction()
    section,diag = search(name,rim_votes(v,mask))
    print(diag)
    (base/'cap-evidence.json').write_text(json.dumps(diag,indent=2))
    section.to_csv(base/'cap.csv',index=False,float_format='%.5f')
    for part,p in section.groupby('part'):
        print('New section',part,p[['x','near','split','rim']].iloc[[0,-1]].round(2))
        contact(p)
        x0,x1 = p.x.min()-60,p.x.max()+60
        lo,hi = round(min(p.rim.min(),p.near.min()))-30,round(max(p.rim.max(),p.near.max()))+30
        copies = []
        for g in [cv2.imread(str(base/'surface.png'),0).astype('float32'),*v]:
            copies.append(cv2.resize(g[lo:hi,x0:x1],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
        save(base/f'stripe-windows-{part}.jpg',np.clip(np.vstack(copies),0,255).astype('uint8'))


def run_approach_extension():
    cv2.setNumThreads(2)
    build()


# --- freeze_queue_modes ---
# Refit flow evidence before the registration anchor, not over the replay.


def freeze():
    raw=pd.read_csv(base/"occupancy.csv")
    train=raw[raw.source_frame<cal["reference_frame"]]
    d=active(train)
    for i,(start,end) in enumerate(WINDOWS):
        d.loc[(d.source_frame/FPS).between(start-.1,end),"window"]=i
    pieces=[]
    for key,_,face in faces():
        f=d.assign(link=key,r=sample(d,face),unmasked=sample(d,face,"unmasked_y"),
                   axial=(d.x-face.x.min())/(face.x.max()-face.x.min()))
        pieces.append(f[f.r.between(EDGE,1-EDGE)])
    rows=[]
    for key,f in pd.concat(pieces).groupby("link"):
        pooled=modes(f.r)
        checks=[modes(r,bw) for name,r,bw in trials(f)
                if name in ("all","early","late","west","east","bandwidth-0.085","unmasked")]
        stable=all(t["support"] and abs(t["split"]-pooled["split"])<=BAND_GUARD for t in checks)
        rows.append(dict(link=key,**pooled,supported=stable,last_frame=int(train.source_frame.max())))
    return pd.DataFrame(rows)


def run_freeze_queue_modes():
    from pathlib import Path
    data=freeze()
    print(data)
    data.to_csv(Path(__file__).with_name("queue_modes.csv"),index=False,mode="x")


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "approach_modes": run_approach_modes,
        "approach_assign": run_approach_assign,
        "approach_audit": run_approach_audit,
        "approach_hold": run_approach_hold,
        "approach_extension": run_approach_extension,
        "freeze_queue_modes": run_freeze_queue_modes,
    })
