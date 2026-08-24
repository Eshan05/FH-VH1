"""East routes. See README.md for study names."""

import argparse
import json
import numpy as np
import junction_evidence as audit
import sys
from junction_evidence import collect, replay, repo, stride, cv2, pd, passages, alignment
from approach_views import base, FPS, cal, out, TO_EN, transform, WINDOWS, images, S, T, save, stabilization
from road_base import capfile, BG, DARK, GOLD, INK, LIGHT, line, movie, pixels, text, titles
from approach_routes import load
from approach_rules import faces
from junction_geometry import dest as junction, cross_sections, qualified
from road_studies import feature

# --- east_replay ---
# Replay the existing detector and tracker once, from the old start through EOF.


dest = base.parent / 'eastbound'
run = dest / 'continuous'


def schedule():
    prior = sorted(pd.read_csv(base/'positions.csv', usecols=['source_frame']).source_frame.unique())
    cap = cv2.VideoCapture(str(capfile))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .001:
            raise ValueError('Missing or different source')
        stop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    first = int(prior[0])
    frames = list(range(first, stop, stride))
    if frames[:len(prior)] != prior or len(frames) <= len(prior):
        raise ValueError('Not an extension of the existing sample times')
    return {round(first/FPS): frames}


def check_settings():
    def config(folder):
        return json.loads((repo/'artifacts'/folder/'summary.json').read_text())['config']

    old = config('l3/approach30/tracking')
    current = config('pybench/trtIntersection120')
    keys = ('backend model tracker device stride mode tile_size tile_merge overlap '
            'image_size roi_config confidence nms_iou track_high_confidence track_buffer fp16')
    difference = [k for k in keys.split() if old[k] != current[k]]
    if difference:
        raise ValueError(f'Settings changed: {difference}')


def run_east_replay():
    args = argparse.ArgumentParser()
    args.add_argument('step', choices=('collect', 'project'))
    step = args.parse_args().step
    cv2.setNumThreads(2)
    check_settings()
    clips = schedule()
    key, = clips
    print(key, 's through last sample', clips[key][-1], len(clips[key]), 'frames', flush=True)
    if step == 'collect':
        dest.mkdir(exist_ok=True)
        collect(run, clips)
    else:
        if (run/f'input-{key}.csv').exists():
            raise FileExistsError('Projected tracks already saved')
        replay(run, clips)


# --- east_approach ---
# All observations on the inbound eastern movement, not just completed crossings.


INBOUND = 'NW-E'
OUTBOUND = 'SE-E'


def section(link):
    parts = [g for name, _, g in faces() if name == link]
    if len(parts) != 1:
        raise ValueError('Expected one surveyed interval per carriageway')
    return parts[0].sort_values('x')


def approach():
    k, step = load()
    if step != stride:
        raise ValueError('Sample times changed')
    previous = pd.read_csv(junction/'transitions.csv')
    w = k[k.link.eq(INBOUND)].copy()
    if not w.direction.eq('E').all() or not w.travel.eq('in').all():
        raise ValueError('Link changed direction')
    if w.duplicated(['source_frame', 'track_id']).any():
        raise ValueError('Duplicate centre')

    # A continuous source piece can temporarily leave this link. Never draw
    # a line across that interval or over a gap within the same tracker ID.
    w['run'] = (w.piece.ne(w.piece.shift()) | w.source_frame.diff().ne(stride)).cumsum()
    w['in_crossing_view'] = w.piece.isin(previous.piece)
    w['other_piece_of_crossing_id'] = ~w.in_crossing_view & w.track_id.isin(previous.track_id)
    return w


def summary(w):
    q = w.groupby('run').agg(
        track_id=('track_id','first'), piece=('piece','first'), kind=('class_name','first'),
        first=('source_frame','first'), last=('source_frame','last'),
        x0=('x','first'), x1=('x','last'), samples=('source_frame','size'),
        painted=('measured_lane','count'), in_crossing_view=('in_crossing_view','first'),
        extra_fragment=('other_piece_of_crossing_id','first'))
    sec = section(INBOUND)
    q['spans_probes'] = (q.x0 <= sec.x.min()) & (q.x1 >= sec.x.max())
    return q


def save_layer(name, entries):
    layer = dict(type='FeatureCollection', name=name, calibration=cal,
                 attribution=json.loads((out/'network.geojson').read_text())['attribution'],
                 features=entries)
    (dest / (name+'.geojson')).write_text(json.dumps(layer, allow_nan=False, separators=(',',':')))


def main():
    w = approach()
    runs = summary(w)
    dest.mkdir(exist_ok=True)
    cols = ('source_frame time_s track_id piece run class_name x y lon lat link motion '
            'measured_lane reason in_crossing_view other_piece_of_crossing_id').split()
    w[cols].to_csv(dest/'observations.csv',index=False,float_format='%.8f')
    runs.to_csv(dest/'runs.csv',float_format='%.6f')
    entries = []
    for tag,g in w.groupby('run'):
        xy = g[['lon','lat']].values.tolist()
        attrs = runs.loc[tag].to_dict()
        attrs.update(run=int(tag), link=INBOUND, stride=stride)
        geom = (dict(type='LineString',coordinates=xy) if len(xy)>1 else
                dict(type='Point',coordinates=xy[0]))
        entries.append(dict(type='Feature',properties=attrs,geometry=geom))
    save_layer('approach', entries)

    lo,hi = section(INBOUND).x.agg(['min','max'])
    mid = (lo+hi)/2
    parts = {'all':w, 'upstream':w[w.x.between(lo,mid)],
             'downstream':w[(w.x>mid)&(w.x<=hi)],'outside probes':w[~w.x.between(lo,hi)]}
    rows = []
    for name,g in parts.items():
        rows.append(dict(region=name,frames=g.source_frame.nunique(),ids=g.track_id.nunique(),
                         samples=len(g),painted=g.measured_lane.notna().sum(),
                         in_previous_continuous=int(g.in_crossing_view.sum()),
                         in_previous_separate=int(g.other_piece_of_crossing_id.sum()),
                         other=int((~g.in_crossing_view & ~g.other_piece_of_crossing_id).sum())))
    report = pd.DataFrame(rows)
    report.to_csv(dest/'coverage.csv',index=False)
    print(report.to_string(index=False))
    print('Spanning the measured approach')
    print(runs[runs.spans_probes].to_string())


def run_east_approach():
    main()


# --- east_span ---
# Check uninterrupted eastbound traffic against the existing outer sections.


def check_prefix():
    # Compare raw centres, not rounded map coordinates. Numeric ID equality by
    # itself is not enough: a restart can reuse the same IDs on other vehicles.
    old = pd.read_csv(repo/'artifacts/l3/approach30/tracking/tracks.csv')
    new = pd.read_csv(run/'tracks.csv')
    keys = ['source_frame','track_id']
    early = new[new.source_frame<=old.source_frame.max()]
    a = old[keys+['class_name','center_x','center_y']].merge(
        early, on=keys, how='outer', validate='1:1', indicator=True)
    a['raw_px'] = np.hypot(a.center_x-a.x, a.center_y-a.y)
    # The old CSV saved two decimal places per coordinate.
    a['agrees'] = (a._merge.eq('both') & a.raw_px.le(.01)
                   & a.class_name_x.eq(a.class_name_y))
    result = a.groupby('track_id').agg(first=('source_frame','min'),last=('source_frame','max'),
        rows=('source_frame','size'),matched=('agrees','sum'),max_px=('raw_px','max'))
    result.to_csv(dest/'prefix.csv',float_format='%.7f')
    print('Raw prefix: old, new, matched, total, max diff',
          len(old),len(early),a.agrees.sum(),len(a),a.raw_px.max())
    return result


def bracket(g, probe):
    """Find real samples on either side of a measured section, never fill a gap."""
    x,y,f = (g[name].to_numpy() for name in ['x','y','source_frame'])
    crossing = (x[:-1]<=probe.x) & (x[1:]>=probe.x) & (x[1:]>x[:-1])
    start,stop = sorted([probe.median_y,probe.edge_y])
    inside = (y>=start)&(y<=stop)
    pair = np.flatnonzero(crossing & inside[:-1] & inside[1:] & (np.diff(f)==stride))
    return int(f[pair[0]]) if len(pair) else None


def results(t, clip, stamps):
    # Use the unchanged main road gates and omit overlapping survey windows
    # from side A. Gate qualification doesn't use the candidate's final route.
    overlaps = [i for i,(a,b) in enumerate(WINDOWS) if stamps[0]/FPS<b and stamps[-1]/FPS>a]
    if len(overlaps)>1:
        raise ValueError('Unexpected survey overlap')
    q = cross_sections(t,mode='motion',omit_window=overlaps[0] if overlaps else None)
    start = section(INBOUND).iloc[0]
    finish = section(OUTBOUND).iloc[-1]
    for visit in passages(t,q,clip):
        if visit.origin!=INBOUND:
            continue
        g = t[t.piece.eq(visit.piece)].sort_values('source_frame')
        if g.track_id.nunique()!=1 or not g.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Discontinuous source')
        entry,exit = visit.path.source_frame.iloc[[0,-1]]
        before = g[g.source_frame<=entry]
        after = g[g.source_frame>=exit]
        upstream = bracket(before,start)
        through = visit.destination==OUTBOUND
        downstream = bracket(after,finish) if through else None
        reaches = bool(through and before.x.min()<=start.x and after.x.max()>=finish.x)
        full = bool(upstream is not None and downstream is not None)
        data = dict(track_id=visit.track,piece=visit.piece,destination=visit.destination,
                    first=int(g.source_frame.iloc[0]),last=int(g.source_frame.iloc[-1]),
                    entry=int(entry),exit=int(exit),n=len(g),x_first=g.x.iloc[0],x_last=g.x.iloc[-1],
                    upstream=upstream,downstream=downstream,spans_x=reaches,both_sections=full)
        yield data,g


def span_main():
    prior = check_prefix()
    clips = schedule()
    clip, = clips
    stamps = clips[clip]
    m = pd.read_csv(run/'alignment.csv')
    if m.source_frame.tolist()!=stamps or m.residual_px.max()>1 or m.inliers.min()<250:
        raise ValueError('Check registration')
    raw = pd.read_csv(run/f'input-{clip}.csv')
    t = raw[~raw.class_name.isin(['person','bicycle'])].copy()
    print('Samples, minimum inliers, maximum residual',len(m),m.inliers.min(),m.residual_px.max())
    stats, entries = [], []
    for info,g in results(t,clip,stamps):
        xy = transform(TO_EN,g[['x','y']].values)
        entries.append(feature('eastbound approach movement','LineString',xy,
                               stride=stride,**info))
        stats.append(info)
    table = pd.DataFrame(stats)
    for col in ['upstream','downstream']:
        table[col] = table[col].astype('Int64')
    table.to_csv(dest/'movements.csv',index=False,float_format='%.6f')
    save_layer('movements',entries)
    print(table.groupby('destination').agg(
        paths=('track_id','size'),from_start=('upstream','count'),
        spans_x=('spans_x','sum'),both_sections=('both_sections','sum')))
    print(table[table.spans_x].to_string(index=False))
    for track in table[table.spans_x].track_id:
        if track in prior.index:
            print('Raw prefix for',track,prior.loc[track].to_dict())


def run_east_span():
    span_main()


# --- east_extent ---
# Measure the outer sections before applying any intersection filters.


def tracks():
    clips = schedule()
    clip, = clips
    raw = pd.read_csv(run/f'input-{clip}.csv')
    return raw[~raw.class_name.isin(['person','bicycle'])].sort_values(['track_id','source_frame'])


def outer(k):
    left, right = section(INBOUND).iloc[0], section(OUTBOUND).iloc[-1]
    for idx,g in k.groupby('track_id'):
        if g.x.min() > left.x and g.x.max() < right.x:
            continue
        a = bracket(g,left)
        b = bracket(g if a is None else g[g.source_frame>a],right)
        if a is None and b is None:
            continue
        yield dict(track_id=idx,kind=g.class_name.mode().iat[0],upstream=a,downstream=b)


def extent(k):
    obs = pd.DataFrame(outer(k))
    begin,end = k.source_frame.agg(['min','max'])/FPS
    exclude = [i for i,(a,b) in enumerate(WINDOWS) if begin<b and end>a]
    if len(exclude)>1:
        raise ValueError('Unexpected survey overlap')
    q = cross_sections(k,'motion',omit_window=exclude[0] if exclude else None)
    votes = qualified(q.assign(lateral='inside'),stride)
    details = []
    for v in obs.dropna().itertuples():
        g = k[k.track_id.eq(v.track_id)]
        subset = g[g.source_frame.between(v.upstream,v.downstream+stride)]
        pieces = subset.piece.unique()
        view = g[g.piece.isin(pieces)]
        s = votes[votes.piece.isin(pieces)&votes['first'].ge(v.upstream)&votes['last'].le(v.downstream)]
        at_left = s[s.link.eq(INBOUND)&s.end.eq('in')]['last'].max()
        at_right = s[s.link.eq(OUTBOUND)&s.end.eq('out')]['first'].min()
        missing = (subset.source_frame.diff().dropna()//stride-1).sum()
        details.append(dict(track_id=v.track_id,first=int(view.source_frame.iloc[0]),
                            last=int(view.source_frame.iloc[-1]),entry=at_left,exit=at_right,
                            pieces=len(pieces),observed=len(subset),missing=int(missing)))
    for name in ['upstream','downstream']:
        obs[name] = obs[name].astype('Int64')
    obs.to_csv(dest/'sections.csv',index=False)
    print('Distinct IDs crossing each section:',obs[['upstream','downstream']].count().to_dict())
    summary = obs.merge(pd.DataFrame(details,columns=[
        'track_id','first','last','entry','exit','pieces','observed','missing']),on='track_id')
    summary.to_csv(dest/'candidates.csv',index=False)
    print(summary.to_string(index=False))
    return summary


def gap_pairs(k, data):
    for row in data.itertuples():
        if not row.entry<row.exit:
            continue
        g = k[k.track_id.eq(row.track_id)&k.source_frame.between(row.entry,row.exit)]
        for j in np.flatnonzero(g.source_frame.diff().isin([2*stride,3*stride])):
            a,b = g.iloc[j-1],g.iloc[j]
            yield 'gap',a,b


def run_east_extent():
    extent(tracks())


# --- east_gap ---
# Run the existing two-sided gap audit separately from the baseline cache.


folder = dest/'gap-check'


def gap_main(which):
    cv2.setNumThreads(2)
    check_settings()
    if which=='inspect':
        if (folder/'cases.csv').exists():
            raise FileExistsError('Check previous gap audit')
        k = tracks()
        k['path_id'] = k.track_id
        data = pd.read_csv(dest/'candidates.csv')
        pairs = list(gap_pairs(k,data))
        if not pairs:
            raise ValueError('No testable gaps')
        audit.inspect(folder,inputs=(k,alignment(run)),pairs=pairs)
    elif which=='detect':
        frames = pd.read_csv(folder/'frames.csv')
        if frames.inliers.min()<250 or frames.error.max()>1:
            raise ValueError('Check intervening registration')
        audit.detect(folder,matrices=alignment(run))
    elif which=='score':
        audit.score(folder,tracks=tracks())
        r = pd.read_csv(folder/'results.csv')
        print(r[['trial','before','after','mismatch','status','score','competitor_px','accepted']].to_string(index=False))


def run_east_gap():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['inspect','detect','score'])
    gap_main(parser.parse_args().step)


# --- east_evidence ---
# Separate evidence overlay: never mutate the original samples or gate counts.


def supported(report):
    # The actual continuation must pass and its nearest same-family substitute
    # must have been tested and rejected. Missing controls are not successes.
    for _,case in report.groupby('case'):
        positive = case[case.trial.eq('actual')]
        negative = case[case.trial.eq('swapped')]
        if (len(positive) and positive.accepted.all() and not negative.accepted.any()
                and set(negative.source_frame)==set(positive.source_frame)):
            yield from positive.itertuples()


def separate(k, candidates, checks, seq):
    clip, = seq
    accepted = list(supported(checks))
    for r in candidates.itertuples():
        data = k[k.track_id.eq(r.track_id)&k.source_frame.between(r.first,r.last)].copy()
        data['source'] = 'tracker'
        expected = set(range(r.first,r.last+stride,stride))
        missed = expected-set(data.source_frame)
        extra = [a for a in accepted if a.track_id==r.track_id and a.source_frame in missed]
        if len(extra)!=len(missed) or {a.source_frame for a in extra}!=missed:
            continue
        if extra:
            more = pd.DataFrame([dict(track_id=r.track_id,class_name=r.kind,clip=clip,
                source_frame=a.source_frame,x=a.x,y=a.y,source='redetection') for a in extra])
            data = pd.concat([data,more],ignore_index=True).sort_values('source_frame')
        if not data.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Non-adjacent times in evidence')
        # Only the temporary hypothesis presented to the existing gate test
        # gets a common piece label. Original piece numbers survive in the CSV.
        gate = data.assign(piece=int(data.piece.iloc[0])).reset_index(drop=True)
        passes = [m for m,_ in results(gate,clip,seq[clip])
                  if m['destination']==OUTBOUND and m['both_sections']]
        if len(passes)!=1:
            continue
        data['piece'] = data.piece.astype('Int64')
        data['in_sections'] = data.source_frame.between(r.upstream,r.downstream+stride)
        yield data,passes[0]


def evidence_main():
    candidates = pd.read_csv(dest/'candidates.csv')
    checks = pd.read_csv(folder/'results.csv')
    layers,tables = [],[]
    for g,verified in separate(tracks(),candidates,checks,schedule()):
        print(verified)
        print(g.groupby(['in_sections','source']).size())
        tables.append(g)
        # Keep the gap obvious even in viewers that ignore feature properties.
        for _,part in g.groupby(g.source.ne(g.source.shift()).cumsum()):
            en = transform(TO_EN,part[['x','y']].values)
            shape = feature('eastbound evidence','LineString',en,
                            track_id=verified['track_id'],source=part.source.iloc[0],
                            first=int(part.source_frame.iloc[0]),last=int(part.source_frame.iloc[-1]),
                            stride=stride,samples=len(part))
            geom = shape['geometry']
            if len(part)==1:
                geom.update(type='Point',coordinates=geom['coordinates'][0])
            layers.append(shape)
    if not tables:
        raise ValueError('No complete evidence-supported candidate')
    pd.concat(tables).to_csv(dest/'evidence.csv',index=False,float_format='%.8f')
    save_layer('evidence',layers)


def run_east_evidence():
    evidence_main()


# --- east_video ---
# Same source frames: earlier crossing selection, all eastbound traces, one closer look.


W, H = 1600, 960
MINT = (193, 247, 77)
LILAC = (255, 168, 200)


def window(x, y, scale=1):
    return np.array([[scale,0,-scale*x],[0,scale,-scale*y],[0,0,1.]])


def clock(stamp):
    t = stamp/FPS
    return f'{int(t//60):02d}:{t%60:05.2f}'


def trace(pic, points, color, highlight=False):
    if len(points)>1:
        line(pic, points, color, 3 if highlight else 2)
    xy = tuple(points[-1])
    if highlight:
        cv2.circle(pic, xy, 14, DARK, 6, 16)
        cv2.circle(pic, xy, 14, color, 3, 16)
    cv2.circle(pic, xy, 7, DARK, -1, 16)
    cv2.circle(pic, xy, 5, color, -1, 16)


def output(name, frames, draw, preview, snapshots=()):
    stream = None if preview else movie(dest/(name+'.mp4'), W,H,stride)
    try:
        for f,raw in images(frames):
            board = draw(f,raw)
            if preview or f in snapshots:
                save(dest/f'{name}-{f}.jpg',board)
            if stream is not None:
                stream.stdin.write(board.tobytes())
    finally:
        if stream:
            stream.stdin.close()
            if stream.wait():
                raise RuntimeError(f'{name}: encoding failed')


class Approach:
    def __init__(self):
        self.obs = pd.read_csv(dest/'observations.csv')
        self.runs = pd.read_csv(dest/'runs.csv')
        full = self.runs[self.runs.spans_probes]
        self.focus = full.sort_values('samples',ascending=False).iloc[0]
        self.at = dict(tuple(self.obs.groupby('source_frame')))
        self.frames = sorted(self.at)
        self.history = {}
        for _,g in self.obs.groupby('run'):
            xy = g[['x','y']].values
            for i,r in enumerate(g.itertuples()):
                self.history[r.source_frame,r.track_id] = xy[max(0,i-15):i+1]
        old = self.obs.in_crossing_view | self.obs.other_piece_of_crossing_id
        self.old = self.obs[old].track_id.nunique()
        self.mats = stabilization()
        self.mat = window(0,12)
        shift = self.obs[self.obs.run.eq(self.focus.run)].set_index('source_frame').x
        # Smooth the camera only. All dots use the recorded centre at the current sample.
        self.left = (shift.reindex(self.frames).ffill().bfill()
                     .rolling(9,center=True,min_periods=1).mean()-285).clip(0,W-580)
        pts = pixels(self.mat,self.obs[['x','y']].values)
        if not ((pts>=0)&(pts<[W,220])).all():
            raise ValueError('Observed position outside video crop')

    def draw(self,f,raw):
        mat = S@T@self.mats[f]
        plain = cv2.warpPerspective(raw,self.mat@mat,(W,220),borderValue=BG)
        frame = np.full((H,W,3),BG,'uint8')
        old,full = frame[62:282],frame[338:558]
        old[:],full[:] = plain,plain
        focus = self.focus
        now = self.at[f]
        nprior = 0
        for r in now.itertuples():
            p = pixels(self.mat,self.history[f,r.track_id])
            seen = r.in_crossing_view or r.other_piece_of_crossing_id
            if seen:
                trace(old,p,LILAC)
                nprior += 1
            trace(full,p,GOLD if r.run==focus.run else MINT, r.run==focus.run)
        labels = [text(24,30,'Eastbound   /   Left approach',28,INK,bold=True),
                  text(W-24,30,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm'),
                  text(24,309,f'Previous selection    /    {self.old} crossing IDs',24,LILAC,bold=True),
                  text(W-24,309,f'{nprior} plotted now',21,INK,'rm'),
                  text(24,585,f'All eastbound observations    /    {self.obs.track_id.nunique()} IDs',24,MINT,bold=True),
                  text(W-24,585,f'{len(now)} plotted now',21,INK,'rm')]
        close = window(self.left.loc[f], 62, 2)
        detail = frame[614:944,:1160]
        detail[:] = cv2.warpPerspective(raw,close@mat,(1160,330),borderValue=BG)
        g = now[now.run.eq(focus.run)]
        status = 'Before this run' if f<focus['first'] else 'End of run'
        lane = 'Not assigned'
        if len(g):
            pt = pixels(close,self.history[f,focus.track_id])
            pos = pt[-1]
            cv2.circle(detail,pos,31,DARK,6,16)
            cv2.circle(detail,pos,31,GOLD,3,16)
            status = f'{1+(f-int(focus["first"]))//stride} of {int(focus.samples)}'
            if g.measured_lane.notna().all():
                lane = g.measured_lane.iloc[0].capitalize()
        labels.extend([text(1192,659,f'Track {int(focus.track_id)}',32,GOLD,bold=True),
                       text(1192,730,'Consecutive observations',21,LIGHT),
                       text(1192,775,status,30,INK,bold=True),
                       text(1192,843,'Painted lane',21,LIGHT),
                       text(1192,888,lane,30,INK,bold=True)])
        titles(frame, labels)
        return frame


def run_east_video():
    cv2.setNumThreads(2)
    video = Approach()
    preview = '--preview' in sys.argv
    picks = [video.frames[0], int(video.focus['first']),
             video.frames[len(video.frames)//2], video.frames[-1]]
    output('approach',picks if preview else video.frames,video.draw,preview,picks)


# --- east_entries ---
# Follow everyone crossing the upstream line, regardless of later outcome.


np = np


COLORS = {'far exit':MINT, 'side turn':(238,163,236), 'return':(125,139,255),
          'at cutoff':(255,185,92),'ends early':GOLD}


def entrants():
    data = tracks()
    firsts = pd.read_csv(dest/'sections.csv').dropna(subset=['upstream']).copy()
    firsts['upstream'] = firsts.upstream.astype(int)
    moves = pd.read_csv(dest/'movements.csv')
    end = max(next(iter(schedule().values())))
    stop = section(INBOUND).x.max()
    rows = []
    points = []
    for r in firsts.itertuples():
        g = data[data.track_id.eq(r.track_id)&data.source_frame.ge(r.upstream)].copy()
        moves_after = moves[moves.track_id.eq(r.track_id)&moves.entry.ge(r.upstream)]
        if len(moves_after)>1:
            raise ValueError('Multiple gate pairs: adjudicate rather than picking one')
        to = moves_after.destination.iloc[0] if len(moves_after) else None
        last = int(g.source_frame.iloc[-1])
        if pd.notna(r.downstream):
            status = 'far exit'
        elif to=='south':
            status = 'side turn'
        elif to=='NW-W':
            status = 'return'
        elif last==end:
            status = 'at cutoff'
        elif g.x.max() < stop:
            status = 'ends early'
        else:
            raise ValueError('Unresolved outcome beyond the approach')
        rows.append(dict(track_id=r.track_id,kind=r.kind,upstream=r.upstream,last=last,
                         at_eof=last==end,observed=len(g),pieces=g.piece.nunique(),
                         missing=(last-r.upstream)//stride+1-len(g),last_x=g.x.iloc[-1],
                         last_y=g.y.iloc[-1],strict_exit=to,outcome=status))
        points.append(g.assign(outcome=status))
    return pd.DataFrame(rows),pd.concat(points,ignore_index=True)


def write_tables(table,g):
    table.to_csv(dest/'entrants.csv',index=False,float_format='%.5f')
    g.to_csv(dest/'entrant-points.csv',index=False,float_format='%.8f')
    layers = []
    for pid,a in g.groupby('piece'):
        if not a.source_frame.diff().dropna().eq(stride).all() or a.track_id.nunique()!=1:
            raise ValueError('Gap inside piece')
        en = transform(TO_EN,a[['x','y']].values)
        item = feature('eastbound entry','LineString',en,piece=int(pid),
                       track_id=int(a.track_id.iloc[0]),outcome=a.outcome.iloc[0],
                       first=int(a.source_frame.iloc[0]),last=int(a.source_frame.iloc[-1]),
                       samples=len(a),stride=stride)
        geom = item['geometry']
        if len(a)==1:
            geom.update(type='Point',coordinates=geom['coordinates'][0])
        layers.append(item)
    save_layer('entrants',layers)
    print(pd.crosstab(table.kind,table.outcome))
    print('Steps / pieces / early breaks',len(g),len(layers),table.missing.sum())


class Entries:
    def __init__(self,table,data):
        self.mats = alignment(run)
        self.frames = list(range(int(table.upstream.min()),max(self.mats)+1,stride))
        self.full = window(-80,-114,.5)
        self.close = window(0,12)
        self.table = table
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.chart = np.full((238,W,3),(33,31,26),np.uint8)
        for probe in self.probes:
            x = round((probe.x+80)/2)
            cv2.line(self.chart,(x,0),(x,len(self.chart)),(104,96,92),1)
        self.lines = {}
        self.at = {f:[] for f in self.frames}
        pieces = sorted(data.groupby('piece'),key=lambda t:t[1].outcome.iloc[0]=='far exit')
        for pid,g in pieces:
            pts = pixels(self.full,g[['x','y']].values)
            near = pixels(self.close,g[['x','y']].values)
            if np.any(pts<0) or np.any(pts>=[W,232]):
                raise ValueError('Position outside frame')
            outcome = g.outcome.iloc[0]
            col = COLORS[outcome]
            timeplot = np.array([(x,self.time_y(f)) for x,f in zip(pts[:,0],g.source_frame)],np.int32)
            self.lines[pid] = pts,near,timeplot,col
            for i,f in enumerate(g.source_frame):
                self.at[f].append((pid,i))
            line(self.chart,timeplot,tuple(round(.66*v) for v in col),
                 3 if outcome=='far exit' else 1,False)
            cv2.circle(self.chart,timeplot[-1],3,col,-1,16)

    def time_y(self,frame):
        return 8+round((len(self.chart)-16)*(frame-self.frames[0])/(self.frames[-1]-self.frames[0]))

    def draw(self,f,raw):
        m = S@T@self.mats[f]
        frame = np.full((H,W,3),BG,np.uint8)
        upper,wide,plot = frame[61:285],frame[343:575],frame[635:873]
        for pane,mat,probes in [(upper,self.close,self.probes[:1]),(wide,self.full,self.probes)]:
            pane[:] = cv2.warpPerspective(raw,mat@m,(W,len(pane)),borderValue=BG)
            for r in probes:
                line(pane,pixels(mat,[[r.x,r.edge_y],[r.x,r.median_y]]),INK,2)
        plot[:] = self.chart
        y = self.time_y(f)
        cv2.line(plot,(0,y),(W,y),LIGHT,1,16)
        for pid,i in self.at[f]:
            far,near,graph,col = self.lines[pid]
            for pane,pts in [(wide,far),(upper,near)]:
                a,b = pts[i]
                if not (0<=a<W and 0<=b<len(pane)):
                    continue
                tail = pts[max(0,i-12):i+1]
                if len(tail)>1:
                    line(pane,tail,col,2)
                cv2.circle(pane,(a,b),7,BG,-1,16)
                cv2.circle(pane,(a,b),5,col,-1,16)
            cv2.circle(plot,graph[i],6,BG,-1,16)
            cv2.circle(plot,graph[i],4,col,-1,16)
        count = len(self.table[self.table.upstream.le(f)])
        labels = [text(22,30,'Left approach    /    Eastbound entries',28,INK,bold=True),
                  text(W-22,30,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm'),
                  text(22,313,'Whole road',25,INK,bold=True),
                  text(W-22,313,f'{count} IDs entered       /       {len(self.at[f])} marked now',22,LIGHT,'rm'),
                  text(22,604,'Position along road    /    Time runs downward',23,INK,bold=True),
                  text(W-22,604,'Original samples only      /      Gaps left open',21,LIGHT,'rm'),
                  text(22,917,'Final outcome',22,INK,bold=True)]
        counts = self.table.outcome.value_counts()
        for j,(status,colour) in enumerate(COLORS.items()):
            x = 251+268*j
            cv2.circle(frame,(x,918),8,colour,-1,16)
            caption = {'at cutoff':'open at end','ends early':'end early',
                       'side turn':'side turns'}.get(status,status)
            labels.append(text(x+21,917,f'{counts.get(status,0)}   {caption}',24,colour,bold=True))
        titles(frame,labels)
        return frame


def run_east_entries():
    import sys
    cv2.setNumThreads(2)
    table,data = entrants()
    if '--tables' in sys.argv:
        write_tables(table,data)
    else:
        view = Entries(table,data)
        picks = [view.frames[i] for i in [0,len(view.frames)//3,len(view.frames)*2//3,-1]]
        preview = '--preview' in sys.argv
        output('entries',picks if preview else view.frames,view.draw,preview,picks)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "east_replay": run_east_replay,
        "east_approach": run_east_approach,
        "east_span": run_east_span,
        "east_extent": run_east_extent,
        "east_gap": run_east_gap,
        "east_evidence": run_east_evidence,
        "east_video": run_east_video,
        "east_entries": run_east_entries,
    })
