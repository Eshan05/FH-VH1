"""Approach routes. See README.md for study names."""

import json
import sys
from approach_views import np, pd, base, out, cal, TO_EN, transform, PPM, FPS, cv2, S, T, W, H, images, matrices, stabilization, sheet, PULSE, REPLAY, save, lanes, interp, BG, titles, text, INK, links, WINDOWS, FIND, en
from approach_rules import faces, sample, EDGE, directed, assign, paint_link, compare, TOL, PREVIOUS, FRESH
from road_studies import feature, base_map
from pathlib import Path
from collections import defaultdict
from road_base import GOLD, LIGHT, line, LANES, View, movie, pixels, DARK, TURNS

# --- approach_paths ---
# Audit lateral movement only on uninterrupted, measured stretches of a track.


DWELL = .60
BRIDGE = 4.
MIN_ADVANCE = 1.  # working model metres, not an absolute speed threshold


def load():
    k = pd.read_csv(base/'positions.csv',low_memory=False)
    for col in ('link','where','basis','travel'):
        k[col] = k[col].fillna('')
    k = k.sort_values(['piece','source_frame']).reset_index(drop=True)
    stride = int(k.groupby('piece').source_frame.diff().mode().iloc[0])
    return k, stride


def intervals(k, stride, fields):
    stop = k.source_frame.diff().ne(stride) | k.piece.ne(k.piece.shift())
    for field in fields:
        stop |= k[field].ne(k[field].shift())
    for _,g in k.groupby(stop.cumsum(),sort=False):
        yield g


def bouts(g, dwell, stride):
    for q in intervals(g,stride,['where','map_part']):
        if not q['where'].iloc[0]:
            continue
        if (q.source_frame.iloc[-1]-q.source_frame.iloc[0])/FPS>=dwell:
            yield q


def changes(k, stride, dwell=DWELL, extra_guard=0.):
    """Each event has two real endpoints and an observed interior sign reversal."""
    rows = []
    for g in intervals(k[k.interior].copy(),stride,['link','map_part','basis']):
        if extra_guard>0:
            g = g.copy()
            g.loc[g.delta.abs()<extra_guard,'where'] = ''
        stable = list(bouts(g,dwell,stride))
        for p,q in zip(stable,stable[1:]):
            a,b = p.iloc[-1],q.iloc[0]
            if a['where']==b['where']:
                continue
            middle = g[g.source_frame.between(a.source_frame,b.source_frame)]
            d = middle.delta.to_numpy()
            if not np.isfinite(d).all():
                raise ValueError('Missing interior lateral offsets')
            flips = np.flatnonzero(np.diff(d>=0))
            if not len(flips):
                raise ValueError('No sign reversal for opposing assignments')
            # Bracket the last observed reversal into the new side. Do not
            # interpolate a fictitious frame when the centre is at the border.
            left,right = middle.iloc[flips[-1]],middle.iloc[flips[-1]+1]
            duration = (b.source_frame-a.source_frame)/FPS
            metres = b.section_m-a.section_m
            why = ('long ambiguity' if duration>BRIDGE else
                   'no advance' if metres<MIN_ADVANCE else
                   'recrossing' if len(flips)!=1 else 'sustained')
            rows.append(dict(track_id=a.track_id,piece=a.piece,path_id=a.path_id,
                             link=a.link,basis=a.basis,class_name=a.class_name,
                             before=a['where'],after=b['where'],
                             start=p.source_frame.iloc[0],depart=a.source_frame,
                             bracket_lo=left.source_frame,bracket_hi=right.source_frame,
                             arrive=b.source_frame,finish=q.source_frame.iloc[-1],
                             from_u=p.delta.median(),to_u=q.delta.median(),
                             bracket_s=duration,advance_m=metres,reversals=len(flips),status=why))
    return pd.DataFrame(rows)


def gate_end(k, frame, name, inbound, stride):
    q = k.sort_values('source_frame',ascending=not inbound)
    if q.empty or q.source_frame.iloc[0]!=frame or q.link.iloc[0]!=name:
        raise ValueError('Gate frame missing')
    cut = (q.link.ne(name) | q.source_frame.diff().abs().fillna(stride).ne(stride)).cumsum()
    q = q[cut.eq(0)]
    if q.basis.iloc[0]=='':
        return dict(label='',basis='branch',stamp=None,age_s=None)
    v = list(bouts(q.sort_values('source_frame'),DWELL,stride))
    if not v:
        return dict(label='',basis=q.basis.iloc[0],stamp=None,age_s=None)
    r = v[-1].iloc[-1] if inbound else v[0].iloc[0]
    return dict(label=r['where'],basis=r.basis,stamp=int(r.source_frame),
                age_s=abs(r.source_frame-frame)/FPS)


def routes(k, stride):
    m = pd.read_csv(out/'movements.csv')
    visits = []
    for ev in m[m.model.eq('road') & m.counted].itertuples():
        g = k[k.path_id.eq(ev.path_id)]
        q = g[g.source_frame.between(ev.entry_frame,ev.exit_frame)]
        if q.piece.nunique()!=1 or not q.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Discontinuous crossing')
        h = g[g.piece.eq(q.piece.iloc[0])]
        a = gate_end(h[h.source_frame<=ev.entry_frame],ev.entry_frame,ev.origin,True,stride)
        b = gate_end(h[h.source_frame>=ev.exit_frame],ev.exit_frame,ev.destination,False,stride)
        visits.append(dict(track_id=ev.track_id,piece=q.piece.iloc[0],path_id=ev.path_id,
                           origin=ev.origin,destination=ev.destination,movement=ev.movement,
                           entry_frame=ev.entry_frame,exit_frame=ev.exit_frame,
                           **{'in_'+n:v for n,v in a.items()},**{'out_'+n:v for n,v in b.items()}))
    visits = pd.DataFrame(visits)
    for col in ('in_stamp','out_stamp'):
        visits[col] = visits[col].astype('Int64')
    return visits


def metrics(k):
    frames = np.sort(k.source_frame.unique())
    summaries = []
    for (name,basis),g in k[k.basis.ne('')].groupby(['link','basis']):
        for label in ['median','outer','']:
            q = g[g['where'].eq(label)]
            counts = q.groupby('source_frame').size().reindex(frames,fill_value=0)
            for stamp,n in counts.items():
                summaries.append([stamp,name,basis,label or 'unassigned',n])
    return pd.DataFrame(summaries,columns='source_frame link basis label observations'.split())


def layers(k, stride, events):
    modes = pd.read_csv(base/'modes.csv').set_index('link')
    original = json.loads((out/'network.geojson').read_text())
    items = [f for f in original['features'] if f['properties']['role'] in
             ('lane','lane axis','side approach','desire line')]
    def support(link,part,side):
        p = k[k.link.eq(link) & k.map_part.eq(part) & k['where'].eq(side)]
        return dict(samples=len(p),tracks=int(p.track_id.nunique()))
    cap = pd.read_csv(base/'cap.csv')
    for (link,part),p in cap.groupby(['link','part']):
        # The extension remains a separate measurement. No bridge to the
        # prior polygon is implied across either independently guarded cap.
        for side,l,r in [('median','near','split'),('outer','split','rim')]:
            start = p[['x',l]].values
            ring = np.vstack([start,p[['x',r]].values[::-1],start[:1]])
            items.append(feature('paint extension','Polygon',transform(TO_EN,ring),
                                 link=link,part=int(part),basis='paint end',lane=side,
                                 **support(link,part,side)))
    for link,part,face in faces():
        if k.loc[k.link.eq(link),'basis'].eq('paint').any():
            continue
        vote = modes.loc[link]
        basis = 'streams' if vote.supported else 'geometry'
        split = float(vote.split) if vote.supported else .5
        x = face.x.to_numpy()
        a,b = face.median_y.to_numpy(),face.edge_y.to_numpy()
        def points(u):
            return transform(TO_EN,np.column_stack([x,a+(b-a)*u]))
        tags = dict(link=link,basis=basis,part=int(part))
        items.append(feature('reference split','LineString',points(split),**tags))
        for side,low,high in [('median',0.,split),('outer',split,1.)]:
            p = points(low)
            ring = np.vstack([p,points(high)[::-1],p[:1]])
            items.append(feature('unmarked band','Polygon',ring,side=side,**tags,
                                 **support(link,part,side)))
            if vote.supported:
                u = vote.low if side=='median' else vote.high
                line = points(u)
                if link.endswith('-W'):
                    line = line[::-1]
                items.append(feature('stream axis','LineString',line,side=side,**tags))
    for e in events.itertuples():
        q = k[k.piece.eq(e.piece)&k.source_frame.between(e.start,e.finish)]
        if not q.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Event would cross a gap')
        tags = {n:v for n,v in e._asdict().items() if n!='Index'}
        items.append(feature('lateral observation','LineString',transform(TO_EN,q[['x','y']]),**tags))
    for q in intervals(k[k['where'].ne('')],stride,['link','map_part','where']):
        r = q.iloc[0]
        tags = dict(link=r.link,part=int(r.map_part),basis=r.basis,side=r['where'],
                    track_id=int(r.track_id),piece=int(r.piece),first_frame=int(r.source_frame),
                    last_frame=int(q.source_frame.iloc[-1]),stride=stride)
        xy = transform(TO_EN,q[['x','y']])
        if len(q)==1:
            # Preserve isolated observations as points, never fabricated lines.
            item = feature('assigned centre','Point',xy,**tags)
            item['geometry']['coordinates'] = item['geometry']['coordinates'][0]
            items.append(item)
        else:
            items.append(feature('assigned path','LineString',xy,**tags))
    layer = dict(type='FeatureCollection',calibration=cal,name='approach paths',
                 attribution=original['attribution'],features=items)
    (base/'approaches.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))


def main():
    k, stride = load()
    events = changes(k,stride)
    events.to_csv(base/'changes.csv',index=False,float_format='%.5f')
    print(events[['track_id','before','after','depart','bracket_lo','arrive','from_u','to_u','reversals','status']].round(3).to_string(index=False))
    tests = []
    for seconds, floor in [(.4,0),(.6,0),(1.,0),(.6,.10),(.6,.12)]:
        study = changes(k,stride,seconds,floor)
        for basis in ('paint','paint end','streams','geometry'):
            good = study[study.status.eq('sustained') & study.basis.eq(basis)] if len(study) else study
            ids = ' '.join(map(str,good.track_id)) if len(good) else ''
            tests.append([seconds,floor,basis,len(good),ids])
    pd.DataFrame(tests,columns='dwell_s extra_guard basis count ids'.split()).to_csv(
        base/'change-sensitivity.csv',index=False)
    r = routes(k,stride)
    r.to_csv(base/'gate-context.csv',index=False,float_format='%.4f')
    print('Gate context',pd.crosstab(r.in_label.ne(''),r.out_label.ne('')))
    metrics(k).to_csv(base/'counts.csv',index=False)
    layers(k,stride,events)


def run_approach_paths():
    main()


# --- approach_context ---
# Secondary observations, not lane assignments, new persistent IDs or filled gaps.


TEST = Path(__file__).with_name('approach_test.csv')


def choose():
    seen = set(pd.read_csv(PREVIOUS).source_frame) | set(pd.read_csv(FRESH).source_frame)
    requested = []
    for clip,indices in [(PULSE,[12,29,37]),(REPLAY,[5,41,86,133])]:
        frames = sorted(pd.read_csv(clip).source_frame.unique())
        requested.extend(frames[i] for i in indices)
    if seen.intersection(requested):
        raise ValueError('Use different images for the final check')
    return requested


def supplemental(early, stride, proposals=None):
    # Visible, moving proposals not represented by an existing observation.
    # Reject potentially shared or duplicate matches before testing continuity.
    if proposals is None:
        proposals = pd.read_csv(base/'potential-bodies.csv')
    q = proposals[proposals.forward].copy()
    q['piece'] = q.track_id
    q['clear'] = False
    for f,g in q.groupby('source_frame'):
        found = early.loc[early.source_frame.eq(f),['x','y']].values
        pts = g[['x','y']].values
        n = np.linalg.norm(pts[:,None]-found[None,:],axis=2)
        between = np.linalg.norm(pts[:,None]-pts[None,:],axis=2)
        np.fill_diagonal(between,np.inf)
        q.loc[g.index,'clear'] = (n>2*TOL).all(axis=1) & (between>2*TOL).all(axis=1)
    extra = []
    for name,part,p in faces():
        width = np.median(np.abs(p.edge_y-p.median_y))
        sign = 1 if name.endswith('-E') else -1
        region = q.link.eq(name) & q.clear & q.x.between(p.x.min(),p.x.max())
        for g in intervals(q[region],stride,[]):
            if directed(g,sign,width):
                extra.append(g)
    if not extra:
        return pd.DataFrame()
    t = pd.concat(extra,ignore_index=True)
    t['segment'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
    # This namespace is explicitly local to the supplemental layer.
    if early.track_id.max()>=20000:
        raise ValueError('Candidate namespace collision')
    t['track_id'] = 20000+t.segment
    return assign(t,paint_link(pd.read_csv(REPLAY)))


def fringe(k,stride):
    # Keep the primary layer unchanged. An outer-side observation can be
    # supported without asserting the body is inside a lane or even on asphalt.
    k = k.copy()
    k['fringe'] = ''
    for name,part,p in faces():
        zone = k[k.link.eq(name)&k.map_part.eq(part)&k.basis.isin(['geometry','streams'])]
        if zone.empty:
            continue
        a,b = sample(zone,p),sample(zone,p,'unmasked_y')
        # Both estimates must place the centre near the outer edge or on
        # the outer side. Never expand either estimate by more than its guard.
        both = a.between(.5+EDGE,1+EDGE) & b.between(.5+EDGE,1+EDGE)
        clear = zone.side.eq('outer') | zone.reason.eq('road edge')
        width = np.median(np.abs(p.edge_y-p.median_y))
        for g in intervals(zone[clear&both],stride,[]):
            if not directed(g,1 if name.endswith('-E') else -1,width):
                continue
            ok = g.reason.eq('road edge') & g.side.isna()
            k.loc[g[ok].index,'fringe'] = 'outer'
    return k


def report():
    k,stride = load()
    early = pd.read_csv(base/'earlier-riders.csv')
    q = supplemental(early,stride)
    q.to_csv(base/'supplement.csv',index=False,float_format='%.6f')
    enriched = pd.concat([early,q],ignore_index=True)
    k = fringe(k,stride)
    f = k[k.fringe.ne('')]
    f[['source_frame','track_id','piece','link','class_name','u','fringe','lon','lat']].to_csv(
        base/'fringe.csv',index=False,float_format='%.8f')
    print('Edge observations:',len(f),'across',f.track_id.nunique(),'IDs')
    print('Separate moving candidates:',len(q),'across',q.track_id.nunique(),'short pieces')
    backed = k.copy()
    backed['side'] = backed.side.fillna(backed.fringe)
    runs = {'main':k,'edge evidence':backed,'early':early,'extra evidence':enriched}
    rows,checks = [],[]
    for phase,file in [('first',PREVIOUS),('fresh',FRESH),('test',TEST)]:
        if not file.exists():
            continue
        m = pd.read_csv(file)
        if phase=='test' and set(m.source_frame)!=set(choose()):
            raise ValueError('Check image list')
        m['y'] = m.sheet_y-36
        m['label_id'] = m.index+1
        for name,g in runs.items():
            obs = compare(m[m.source_frame.isin(g.source_frame)],g,name)
            obs['phase'] = phase
            checks.append(obs)
            methods = ['side_hint','side'] if name=='main' else ['side']
            for method in methods:
                col = method+'_result'
                valid = obs[obs.mark.isin(['m','o'])]
                tab = valid[col].value_counts()
                rows.append([phase,name,method,len(valid),*[tab.get(v,0) for v in
                    ['agree','withheld','missing','opposite','wrong link']],
                    obs[col].eq('ambiguous pick').sum(),obs[col].eq('parked pick').sum()])
    df = pd.DataFrame(rows,columns=('phase layer method clear agree withheld missing opposite '
                                     'wrong_link on_ambiguous on_parked').split())
    print(df.iloc[:,:9].to_string(index=False))
    df.to_csv(base/'context-check.csv',index=False)
    pd.concat(checks,ignore_index=True).to_csv(base/'context-inspection.csv',index=False,float_format='%.4f')


def run_approach_context():
    cv2.setNumThreads(2)
    if '--panels' in sys.argv:
        mats = {**matrices(),**stabilization()}
        for stamp,image in images(choose()):
            sheet(cv2.warpPerspective(image,S@T@mats[stamp],(W,H)),stamp)
            print(stamp, flush=True)
    else:
        report()


# --- approach_verify ---
# Recheck transitions on source frames, not smoothed tracker positions.


def border():
    d = pd.read_csv(base/'modes.csv').set_index('link')
    lines = {}
    for name,_,c in lanes():
        if name=='median':
            lines['paint'] = transform(S,c)
    for key,part,p in faces():
        r = d.loc[key,'split'] if d.loc[key,'supported'] else .5
        lines[key,part] = np.column_stack([p.x,p.median_y+r*(p.edge_y-p.median_y)])
    for key,p in pd.read_csv(base/'cap.csv').groupby(['link','part']):
        lines[key] = p[['x','split']].values
    return lines


def offset(line, x, y, direction):
    # Positive towards the roadside, regardless of direction.
    return (y-interp(line,x))*(-1 if direction=='E' else 1)


def features(frame, r):
    w,h = (10,6) if r.class_name=='motorcycle' else (21,10)
    x,y = int(round(r.x)),int(round(r.y))
    if x-w<0 or y-h<0:
        return np.empty((0,1,2),np.float32)
    p = cv2.goodFeaturesToTrack(frame[y-h:y+h+1,x-w:x+w+1], maxCorners=32,
                                 qualityLevel=.01,minDistance=2,blockSize=3)
    if p is None:
        return np.empty((0,1,2),np.float32)
    return p + np.float32([x-w,y-h])


def continue_flow(a, b, points):
    if not len(points):
        return points, np.zeros(0,bool)
    options = dict(winSize=(13,13),maxLevel=2)
    q,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,points,None,**options)
    reverse,back,_ = cv2.calcOpticalFlowPyrLK(b,a,q,None,**options)
    good = (ok.ravel()>0) & (back.ravel()>0) & (np.linalg.norm(reverse-points,axis=2).ravel()<1.)
    return q,good


def displacement(src,dst,good):
    v = (dst-src).reshape(-1,2)[good]
    if len(v)>=4:
        mask = np.linalg.norm(v-np.median(v,axis=0),axis=1)<=1.5
        if mask.sum()>=4 and mask.mean()>.5:
            return [*np.median(v[mask],axis=0),int(mask.sum())]
    return [np.nan,np.nan,0]


def patch_motion(a,b,r):
    # Separate image check using two native samples. No target box or velocity
    # enters the search. Require a unique correlation peak in both directions.
    w,h = (13,8) if r.class_name=='motorcycle' else (27,13)
    rx,ry = 60,26
    def match(src,dst,x,y):
        if x<rx+w or y<ry+h or y+ry+h>=H or x+rx+w>=W:
            return None
        template = src[y-h:y+h+1,x-w:x+w+1]
        window = dst[y-h-ry:y+h+ry+1,x-w-rx:x+w+rx+1]
        scores = cv2.matchTemplate(window,template,cv2.TM_CCOEFF_NORMED)
        _,q,_,(u,v) = cv2.minMaxLoc(scores)
        scores[max(v-4,0):v+5,max(u-4,0):u+5] = -1
        if q<.8 or q-scores.max()<.06:
            return None
        return x+u-rx, y+v-ry
    x,y = round(r.x),round(r.y)
    dest = match(a,b,x,y)
    src = None if dest is None else match(b,a,*dest)
    if src is None or np.hypot(src[0]-x,src[1]-y)>1:
        return np.nan,np.nan
    return dest[0]-x,dest[1]-y


def inspection(plane,stamp,x,y0):
    w,h = 228,180
    x0 = int(np.clip(round(x)-w//2,0,W-w))
    tile = plane[y0:y0+h,x0:x0+w]
    pad = 38
    dst = np.full((2*h+pad,2*w,3),BG,np.uint8)
    dst[pad:] = cv2.resize(tile,(2*w,2*h),interpolation=cv2.INTER_CUBIC)
    labels = [text(12,19,str(stamp),17,INK,bold=True)]
    for y in range(20,h,20):
        cv2.line(dst,(0,2*y+pad),(8,2*y+pad),INK,1)
        labels.append(text(12,2*y+pad,str(y0+y),15,INK))
    for z in range(-80,100,40):
        cx = 2*(w//2+z)
        cv2.line(dst,(cx,pad-7),(cx,pad),GOLD if z==0 else LIGHT,2)
        if z>=-40:
            labels.append(text(cx,17,str(x0+w//2+z),15,GOLD if z==0 else LIGHT,'mm'))
    titles(dst,labels)
    return dst


def run():
    k, stride = load()
    events = pd.read_csv(base/'changes.csv').sort_values('bracket_lo').reset_index(drop=True)
    mats = stabilization()
    lines = border()
    required, picks, frames, plans = defaultdict(list), defaultdict(list), set(), []
    body, body_tiles = defaultdict(list),{}
    trail = int(np.ceil(DWELL*FPS/stride))*stride
    for i,e in enumerate(events.itertuples()):
        start, end = max(e.start,e.depart-trail),min(e.finish,e.arrive+trail)
        plans.append([e.track_id,start,end])
        q = k[k.piece.eq(e.piece) & k.source_frame.between(start,end)]
        if not np.all(np.diff(q.source_frame)==stride):
            raise ValueError('Cannot validate across a gap')
        for r in q.itertuples():
            required[r.source_frame].append(r)
        frames.update(range(start,end+1))
        for j,stamp in enumerate([start,e.bracket_lo,end-stride]):
            home = q[q.source_frame.eq(stamp)].iloc[0]
            target = q[q.source_frame.eq(stamp+stride)].iloc[0]
            # Between-sample image; this x only centres the crop. No synthetic
            # position is scored or entered into the trajectory.
            x = (home.x+target.x)/2
            y0 = int(round(H*(.25 if home.direction=='E' else .5)/20))*20-20
            picks[stamp+stride//2].append((i,j,x,y0))
        if e.basis.startswith('paint'):
            for side,(a,b) in enumerate([(e.start,e.depart),(e.arrive,e.finish)]):
                # Three distinct intervals throughout each stable bout, not the
                # three best-looking places where the silhouette clears the stripe.
                candidates = np.arange(a,b,stride)
                for j,stamp in enumerate(candidates[np.rint(np.linspace(0,len(candidates)-1,3)).astype(int)]):
                    x = k.loc[k.piece.eq(e.piece)&k.source_frame.between(stamp,stamp+stride),'x'].mean()
                    body[stamp+stride//2].append((e.track_id,side,j,x))
                    frames.add(stamp+stride//2)
    steps, tiles, checks = [],{},[]
    last = None
    for f,raw in images(sorted(frames)):
        plane = cv2.warpPerspective(raw,S @ T @ mats[f],(W,H))
        for i,j,x,y0 in picks[f]:
            tiles[i,j] = inspection(plane,f,x,y0)
            checks.append([i,j,f,events.track_id[i],x,y0])
        for track,side,j,x in body[f]:
            body_tiles[track,side,j] = inspection(plane,f,x,80)
        gray = cv2.cvtColor(plane,cv2.COLOR_BGR2GRAY)
        if last!=f-1:
            active = []
        if active:
            xy, ok = continue_flow(previous,gray,xy)
            valid &= ok
        if f in required:
            rows = {r.piece:r for r in required[f]}
            for r,o,z in active:
                if r.piece not in rows:
                    continue
                n = rows[r.piece]
                dx,dy,inliers = displacement(initial[o:z],xy[o:z],valid[o:z])
                ux,uy = patch_motion(initial_gray,gray,r)
                steps.append([r.track_id,r.source_frame,f,r.x,r.y,n.x,n.y,dx,dy,inliers,z-o,
                              np.hypot(n.x-r.x-dx,n.y-r.y-dy),ux,uy,np.hypot(n.x-r.x-ux,n.y-r.y-uy)])
            active, points, cursor = [], [], 0
            for r in rows.values():
                p = features(gray,r)
                active.append((r,cursor,cursor+len(p)))
                points.append(p)
                cursor += len(p)
            initial = np.concatenate(points)
            initial_gray = gray
            xy = initial.copy()
            valid = np.ones(len(xy),bool)
        last, previous = f,gray
    for track in sorted({t for t,side,j in body_tiles}):
        panel = np.vstack([np.hstack([body_tiles[track,side,j] for j in range(3)]) for side in range(2)])
        save(base/f'body-{track}.jpg',panel)
    for page in range(0,len(events),4):
        image = np.vstack([np.hstack([tiles[i,j] for j in range(3)])
                           for i in range(page,min(page+4,len(events)))])
        save(base/f'verify-{page//4}.jpg',image)
    pd.DataFrame(checks,columns='row col frame track_id crop_x y0'.split()).to_csv(
        base/'verify-index.csv',index=False,float_format='%.2f')
    steps = pd.DataFrame(steps,columns=('track_id start end x0 y0 x1 y1 dx dy inliers features '
                                        'residual_px patch_dx patch_dy patch_error_px').split())
    steps.to_csv(base/'verify-flow.csv',index=False,float_format='%.4f')
    report = []
    for e,(_,start,end) in zip(events.itertuples(),plans):
        d = steps[steps.track_id.eq(e.track_id) & steps.start.ge(start) & steps.end.le(end)]
        if len(d)!=(end-start)//stride:
            raise ValueError('Missing frame in optical check')
        if not d.end.sub(d.start).eq(stride).all():
            raise ValueError('Optical step straddles a detection gap')
        t = k[k.piece.eq(e.piece) & k.source_frame.eq(start)].iloc[0]
        ref = lines['paint' if e.basis=='paint' else (e.link,t.map_part)]
        before = offset(ref,t.x,t.y,t.direction)
        after = offset(ref,d.x1.iloc[-1],d.y1.iloc[-1],t.direction)
        estimate = np.nan
        if d.dx.notna().all():
            estimate = offset(ref,t.x+d.dx.sum(),t.y+d.dy.sum(),t.direction)
        dx,dy = d.dx.fillna(d.patch_dx),d.dy.fillna(d.patch_dy)
        combined = np.nan
        if dx.notna().all():
            combined = offset(ref,t.x+dx.sum(),t.y+dy.sum(),t.direction)
        report.append([e.track_id,start,end,len(d),d.dx.count(),d.residual_px.median(),
                       d.residual_px.max(),before,after,estimate,dx.count(),combined])
    tab = pd.DataFrame(report,columns=('track_id start end steps supported median_error_px '
                                       'max_error_px before_px after_px flow_end_px matched combined_end_px').split())
    tab.to_csv(base/'verify-flows.csv',index=False,float_format='%.4f')
    print(tab.round(2).to_string(index=False))
    marks = pd.read_csv(base.parent/'calibration/approach_transitions.csv')
    indexed = pd.DataFrame(checks,columns='row col frame track_id crop_x y0'.split())
    audit = indexed.merge(marks,on=['track_id','frame'],validate='1:1')
    if len(audit)!=len(checks) or audit.frame.isin(k.source_frame).any():
        raise ValueError('Incorrect between-sample checks')
    for row in audit.itertuples():
        event = events.iloc[row.row]
        t = k[k.piece.eq(event.piece) & k.source_frame.eq(row.frame-stride//2)].iloc[0]
        line = lines['paint' if event.basis=='paint' else (event.link,t.map_part)]
        audit.loc[row.Index,'offset_px'] = offset(line,row.x,row.y,t.direction)
    audit.to_csv(base/'verify-marks.csv',index=False,float_format='%.3f')
    print(audit.pivot(index='track_id',columns='col',values='offset_px').round(1))


def run_approach_verify():
    cv2.setNumThreads(2)
    run()


# --- approach_edges ---
# Search for sustained changes in the pavement, separately from bright paint.


def width_prior():
    return np.median([np.median(np.abs((b-a)[:,1])) for _,a,b in links()])


def parked(k):
    """Static large boxes repeatedly obscuring the pavement are not curb edges."""
    q = k[(k.confidence>=.5) & (k.kind!='motorcycle')].copy()
    xy = q[['x','y']].to_numpy()
    remaining = np.ones(len(q),bool)
    tol = .18*q.length.median()
    blocks = []
    for i,pt in enumerate(xy):
        if not remaining[i]:
            continue
        near = (((xy-pt)**2).sum(axis=1) < tol**2) & remaining
        if near.sum() < len(FIND)/3:
            continue
        obs = q[near]
        if obs.source_frame.nunique()<len(FIND)/3:
            continue
        ts = obs.source_frame/FPS
        if sum(ts.between(a-.1,b).any() for a,b in WINDOWS) < 3:
            continue
        blocks.append([*obs[['x','y','length','width']].median(), obs.source_frame.nunique()])
        remaining &= ~near
    return pd.DataFrame(blocks,columns='x y length width frames'.split())


def obstruction(shape, objects):
    mask = np.zeros(shape,np.uint8)
    for r in objects.itertuples():
        d = np.array([r.length,r.width])*.55
        pt = np.array([r.x,r.y])
        cv2.rectangle(mask,np.int32(pt-d),np.int32(pt+d),1,-1)
    return mask


def profile(gray, a, sign, ctr, width, blocked):
    # Offset from a common road centre, not from a learned traffic mode.
    x = np.arange(ctr-width//5, ctr+width//5+1)
    d = np.arange(-width//2, 2*width)
    y = np.rint(interp(a,x)[None,:] + sign*d[:,None]).astype(int)
    mid = (y>1) & (y<len(gray)-2)
    y = np.clip(y, 1, len(gray)-2)
    p = gray[y,x]
    dy = np.abs(gray[y-1,x]-gray[y+1,x])
    dx = np.abs(gray[y,x-1]-gray[y,x+1])
    texture = np.median(np.log1p(dx+dy),axis=1)
    edge = np.median(np.log1p(dy),axis=1)
    window = max(round(width * .085), 3)
    side = np.convolve(texture, np.full(window,1/window), mode='same')
    reach = window//2+2
    diff = np.roll(side, -reach) - np.roll(side, reach)
    # A clipped or black wedge is not a curb. Demand a visible patch on both sides.
    good = (mid & (p>5)).mean(axis=1) > .75
    seen = good & np.roll(good, -window) & np.roll(good, window)
    # Strong single rows are bounded so a parked car cannot win the entire road edge.
    ridge = np.clip(edge - 1.2, 0, 1.8)
    clear = blocked[y,x].mean(axis=1)<.2
    usable = clear & np.roll(clear, window//2) & np.roll(clear,-(window//2))
    return (d, np.where(seen & usable, -1.55*diff + .65*ridge, 0.),
            np.where(seen & usable, diff + ridge, 0.), seen, usable)


def trace(scores, step, scale):
    """Bound slope, and penalize jumps, not a fixed image location."""
    d = np.abs(np.subtract.outer(np.arange(scores.shape[1]), np.arange(scores.shape[1])))
    cost = np.where(d <= np.ceil(step*.14), scale*(d/step)**2, np.inf)
    parents = []
    best = scores[0].copy()
    for row in scores[1:]:
        options = best[:,None]-cost
        parents.append(np.argmax(options,axis=0))
        best = row+np.max(options,axis=0)
    path = [int(np.argmax(best))]
    for p in parents[::-1]:
        path.append(int(p[path[-1]]))
    return np.array(path[::-1])


def bounds(gray, a, b, blocked):
    width = round(width_prior())
    step = round(width*.36)
    sign = np.sign(np.median((b-a)[:,1]))
    x = np.arange(int(a[:,0].min())+width//5+1, int(a[:,0].max())-width//5, step)
    profiles = [profile(gray,a,sign,i,width,blocked) for i in x]
    d = profiles[0][0]
    score_in, score_out, visible, clear = (np.stack([row[i] for row in profiles]) for i in (1,2,3,4))
    rows = np.arange(len(x))
    near = np.where((d >= -.12*width)&(d <= .30*width))[0]
    inside = near[trace(score_in[:,near],step,40)]
    # Mid-carriageway seams and the far side of a parking strip are not the
    # first outside transition. Search for a consistent edge across sections.
    span = np.arange(round(.65*width),round(1.12*width)+1)
    ids = inside[:,None] + span
    score = score_out[rows[:,None],ids]
    cost = .20*((span/width-.88)/.2)**2
    outside = inside + span[trace(score-cost,step,50)]
    valid = visible[rows,inside] & visible[rows,outside]
    dev = np.where(valid,score_out[rows,outside],np.nan)
    origin = interp(a,x)
    return pd.DataFrame(dict(x=x, median_y=origin+sign*d[inside], edge_y=origin+sign*d[outside],
                             divider_score=score_in[rows,inside],outside_score=dev,visible=valid,
                             clear=clear[rows,inside]&clear[rows,outside]))


def paint(views, section):
    # Require strong two-sided contrast in different windows and connected dashes;
    # dashed paint is much more specific than a continuous paving or power line.
    def bright(g):
        return (g > 140) & ((g-np.maximum(np.roll(g,4,axis=0),np.roll(g,-4,axis=0)))>16)
    stable = np.sum([bright(g) for g in views],axis=0) >= len(views)//2+1
    mask = cv2.morphologyEx(stable.astype('uint8'),cv2.MORPH_CLOSE,np.ones((1,6),'uint8'))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    start, stop = section.x.min(), section.x.max()
    anchors = []
    for x,y,w,h,n in stats:
        s,t = x+w/2,y+h/2
        if w<PPM or w>5*PPM or w<3*h or n<w or not start<s<stop:
            continue
        inner, outer = (np.interp(s,section.x,v) for v in (section.median_y,section.edge_y))
        r = (t-inner)/(outer-inner)
        if .30<r<.70:
            anchors.append([x,y,w,h,s,t,r])
    pts = pd.DataFrame(anchors,columns='x y w h s t fraction'.split())
    # A credible transverse location has to recur longitudinally on that link.
    if len(pts):
        pts['aligned'] = (pts.fraction-pts.fraction.median()).abs()<=.065
        ok = pts[pts.aligned]
        span = (ok.s.max()-ok.s.min())/(stop-start)
        accepted = len(ok)>=4 and span>=.4
    else:
        pts['aligned'] = False
        span, accepted = 0., False
    return pts, span, accepted


def edges_main():
    gray = cv2.imread(str(base/'surface.png'),0).astype('float32')
    objects = parked(pd.read_csv(base/'occupancy.csv'))
    objects.to_csv(base/'obstacles.csv',index=False,float_format='%.2f')
    blocked = obstruction(gray.shape,objects)
    views = [cv2.imread(str(base/f'window-{t}.png'),0).astype('float32') for t,_ in WINDOWS]
    smooth = cv2.GaussianBlur(gray,(31,1),0)
    detail = smooth-cv2.GaussianBlur(smooth,(1,25),0)
    save(base/'detail.png',np.clip(128+detail*12,0,255).astype('uint8'))
    im = cv2.cvtColor(gray.astype('uint8'),cv2.COLOR_GRAY2BGR)
    all_faces, all_pts, summary = [], [], []
    for key,a,b in links():
        p = bounds(gray,a,b,blocked)
        p['unmasked_y'] = bounds(gray,a,b,np.zeros_like(blocked)).edge_y
        trial = np.stack([bounds(v,a,b,blocked)[['median_y','edge_y']] for v in views])
        ref = p[['median_y','edge_y']].values
        err = np.abs(trial-ref)
        p['consistent'] = (err.max(axis=2) <= .06*width_prior()).sum(axis=0)
        p['outside_mad'] = np.median(err[:,:,1],axis=0)
        good = (p.visible & p.clear & (p.consistent>=4)
                & (p.divider_score>=1.) & (p.outside_score>=.8))
        p['observed'] = good
        # Allow only short, bracketed gaps in the map edges. Never extend a
        # polygon past the first or last reliable cross-section.
        left = p.x.where(good).ffill()
        right = p.x.where(good).bfill()
        p['covered'] = p.visible & (right-left <= 1.8*width_prior())
        for field in ['median_y','edge_y']:
            p[field] = p[field].where(good).interpolate(limit_area='inside').where(p.covered, p[field])
        p['segment'] = (p.covered & ~p.covered.shift(fill_value=False)).cumsum().where(p.covered,0)
        p['link'] = key
        all_faces.append(p)
        for y in [p.median_y,p.edge_y]:
            points = np.int32(np.round(np.column_stack([p.x,y])))
            for j in range(1,len(p)):
                if p.covered[j] and p.covered[j-1]:
                    shade = LANES['median'] if good[j] and good[j-1] else LIGHT
                    line(im,points[j-1:j+1],shade,1,False)
        pts, span, accepted = paint(views,p[p.visible])
        pts['link'] = key
        all_pts.append(pts)
        print(key,'median/extents',round(p.divider_score.median(),2),round(p.outside_score.median(),2),
              len(pts),'ridges,',pts.aligned.sum(),'aligned spanned',round(span,2),accepted)
        print(p[['x','median_y','edge_y','outside_score']].iloc[::3].to_numpy().round(1).tolist())
        for r in pts.itertuples():
            cv2.rectangle(im,(r.x-2,r.y-3),(r.x+r.w+2,r.y+r.h+3),GOLD if r.aligned else LIGHT,1,16)
        summary.append([key,len(pts),pts.aligned.sum(),span,accepted])
    pd.concat(all_faces).to_csv(base/'surface-probes.csv',index=False,float_format='%.4f')
    pd.concat(all_pts).to_csv(base/'ridges.csv',index=False,float_format='%.4f')
    pd.DataFrame(summary,columns='link candidates aligned span supported'.split()).to_csv(
        base/'paint.csv',index=False,float_format='%.4f')
    save(base/'surface-probes.jpg',im)


def run_approach_edges():
    cv2.setNumThreads(2)
    edges_main()


# --- approach_video ---
# Map, directions and observation-time positions. No interpolated markers.


TEAL = (188,244,68)
AMBER = (69,183,255)
SUBTLE = (186,181,169)
BAR = (58,55,49)
FILL = {'median':TEAL,'outer':AMBER,'':INK}
WIDTH,HEIGHT = 1600,1000


def point(im,xy,label,scale=1):
    r = (5 if label else 4)*scale
    cv2.circle(im,xy,r+1,DARK,-1,16)
    cv2.circle(im,xy,r-1,FILL[label],-1 if label else scale,16)


def dashed(img,p,color,step,width=1):
    delta = np.linalg.norm(np.diff(p.astype(float),axis=0),axis=1)
    s = np.r_[0.,np.cumsum(delta)]
    r = np.arange(0,s[-1],step)
    xy = np.rint(np.column_stack([np.interp(r,s,c) for c in p.T])).astype('int32')
    for a,b in zip(xy[::2],xy[1::2]):
        cv2.line(img,a,b,color,width,16)


class Map:
    def __init__(self):
        self.view = View()
        self.background = base_map(self.view)
        self.k,self.stride = load()
        self.groups = dict(tuple(self.k.groupby('source_frame')))
        self.layer = json.loads((base/'approaches.geojson').read_text())['features']
        self.paths = {}
        for g in self.layer:
            if g['properties']['role']!='assigned path':
                continue
            attr = g['properties']
            points = pixels(S,en(g['geometry']['coordinates']))
            for j in range(1,len(points)):
                key = attr['first_frame']+attr['stride']*j,attr['track_id']
                self.paths[key] = points[max(0,j-4):j+1]

    def plan(self,stamp):
        canvas = self.background.copy()
        for r in self.view.cross(stamp).itertuples():
            t = self.view.tracks
            view = t[t.path_id.eq(r.path_id) & t.source_frame.between(max(r.first_frame,stamp-11*self.stride),stamp)]
            p = pixels(self.view.map,view[['east','north']].values)
            if len(p)>1:
                line(canvas,p,TURNS[r.movement],3)
            cv2.circle(canvas,p[-1],8,DARK,-1,16)
            cv2.circle(canvas,p[-1],6,TURNS[r.movement],-1,16)
        return cv2.resize(canvas,(640,376),interpolation=cv2.INTER_AREA)

    def pavement(self,stamp,raw):
        img = cv2.warpPerspective(raw,S@T@self.view.mats[stamp],(W,H))
        overlay = img.copy()
        for g in self.layer:
            a = g['properties']
            tag = a['role']
            if tag not in ['lane','paint extension','unmarked band','reference split']:
                continue
            coords = g['geometry']['coordinates']
            if tag=='reference split':
                curve = pixels(S,en(coords))
                dashed(overlay,curve,INK,8 if a['basis']=='streams' else 4,2)
            else:
                curve = pixels(S,en(coords[0]))
                shade = FILL[a['lane'] if 'lane' in a else a['side']]
                if tag in ['lane','paint extension']:
                    line(overlay,curve,shade,2,False)
                else:
                    dashed(overlay,curve,shade,9,1)
        cv2.addWeighted(overlay,.65,img,.35,0,img)
        p = self.groups[stamp]
        active = p[p.basis.ne('')]
        for r in active.itertuples():
            trail = self.paths.get((stamp,r.track_id))
            if trail is not None:
                line(img,trail,FILL[r.where],1,False)
        for r in active.itertuples():
            point(img,(round(r.x),round(r.y)),r.where)
        return img,active

    def draw(self,stamp,raw):
        img,active = self.pavement(stamp,raw)
        frame = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
        frame[118:468] = img[32:382,:WIDTH]
        frame[580:912,:938] = img[46:378,W-938:]
        frame[555:931,960:] = self.plan(stamp)
        cv2.line(frame,(0,72),(WIDTH,72),BAR,1)
        cv2.line(frame,(0,521),(WIDTH,521),BAR,1)
        cv2.line(frame,(0,954),(WIDTH,954),BAR,1)
        t = (stamp-self.view.frames[0])/FPS
        now = self.view.moves[self.view.moves.last_frame.le(stamp)]
        labels = [
            text(24,36,'Baner Road',31,INK,bold=True),
            text(232,38,'Four carriageways',22,SUBTLE),
            text(606,36,'Median side',21,TEAL),
            text(805,36,'Outer side',21,AMBER),
            text(994,36,'Unassigned',21,INK),
            text(WIDTH-25,36,f'{stamp/FPS:05.1f} s     /     Frame {stamp}',23,INK,'rm',True),
            text(24,976,'Dots: main-link observations only     /     5 samples per second     /     Working height 91.7 m',18,SUBTLE),
            text(WIDTH-24,976,'Map: OpenStreetMap contributors',18,SUBTLE,'rm')]
        for (x,v) in [(586,'median'),(785,'outer'),(974,'')]:
            point(frame,(x,36),v,2)
        def strip(link,y,name,desc,right):
            q = active[active.link.eq(link)]['where']
            labels.extend([text(24,y,name,21,INK,bold=True),text(270,y,desc,20,SUBTLE),
                           text(right-268,y,f'{(q=="median").sum()} median',19,TEAL,'rm',True),
                           text(right-149,y,f'{(q=="outer").sum()} outer',19,AMBER,'rm',True),
                           text(right,y,f'{(q=="").sum()} unassigned',18,INK,'rm')])
        strip('NW-E',95,'NW inbound   \u2192','Painted lanes',1576)
        strip('NW-W',495,'NW outbound   \u2190','Two inferred streams',1576)
        strip('SE-E',552,'SE outbound   \u2192','Side only',918)
        strip('SE-W',932,'SE inbound   \u2190','Side only',918)
        labels.extend([text(966,538,'Junction',20,INK,bold=True),
                       text(1165,538,'Through  '+str(now.movement.eq('through').sum()),19,TURNS['through']),
                       text(1340,538,'Left  '+str(now.movement.eq('left').sum()),19,TURNS['left']),
                       text(1470,538,'Right  '+str(now.movement.eq('right').sum()),19,TURNS['right'])])
        titles(frame,labels)
        cx = round(WIDTH*(t+self.stride/FPS)/self.view.duration)
        cv2.line(frame,(0,HEIGHT-2),(cx,HEIGHT-2),TEAL,3)
        return frame


def render(preview):
    view = Map()
    frames = view.view.frames
    samples = frames if not preview else [frames[i] for i in [0,59,111,149]]
    output = None if preview else movie(base/'carriageways.mp4',WIDTH,HEIGHT,view.stride)
    try:
        for f,raw in images(samples):
            frame = view.draw(f,raw)
            if preview:
                save(base/f'carriageways-{f}.jpg',frame)
            else:
                output.stdin.write(frame.tobytes())
    finally:
        if output:
            output.stdin.close()
            if output.wait():
                raise IOError('Carriageway encoding failed')
    print('Carriageway samples:',len(samples))


def run_approach_video():
    cv2.setNumThreads(2)
    render('--preview' in sys.argv)


# --- approach_context_video ---
# Inspection film for the unmarked approaches; keep diagnostic evidence distinct.


BG = BG
INK = INK


CONTEXT_VIDEO_WIDTH,CONTEXT_VIDEO_HEIGHT = 1600,880
SIDE = 'directional context'
SHORT = 'separate tracklet'
LINK = 'recovered link'


def context_video_layers():
    k,stride = load()
    k['kind'] = np.where(k.link_basis.eq('surface and motion'),LINK,'observed')
    k['place'] = k.side.fillna('')
    f = pd.read_csv(base/'fringe.csv')
    k = k.merge(f[['source_frame','track_id','fringe']],on=['source_frame','track_id'],
                how='left',validate='1:1')
    if k.fringe.count()!=len(f):
        raise ValueError('Orphan edge row')
    k.loc[k.fringe.notna(),'kind'] = SIDE
    k.loc[k.fringe.notna(),'place'] = k.fringe[k.fringe.notna()]
    pulse = pd.read_csv(base/'earlier-riders.csv')
    pulse['kind'] = 'observed'
    more = pd.read_csv(base/'supplement.csv')
    more['kind'] = SHORT
    early = pd.concat([pulse,more],ignore_index=True)
    early['place'] = early.side.fillna('')
    early['piece'] = early.track_id
    for table in [k,early]:
        if table.duplicated(['source_frame','track_id']).any():
            raise ValueError('Observation collision')
    return early,k,stride


def context(early,k,stride):
    items = []
    for clip,table in [('earlier',early),('replay',k)]:
        t = table[table.kind.ne('observed')].sort_values(['piece','source_frame'])
        for g in intervals(t,stride,['link','kind','place']):
            r = g.iloc[0]
            tags = dict(clip=clip,link=r.link,track_id=int(r.track_id),side=r.place,
                        first_frame=int(r.source_frame),last_frame=int(g.source_frame.iloc[-1]),
                        stride=stride)
            p = transform(TO_EN,g[['x','y']])
            if len(p)>1:
                items.append(feature(r.kind,'LineString',p,**tags))
            else:
                obj = feature(r.kind,'Point',p,**tags)
                obj['geometry']['coordinates'] = obj['geometry']['coordinates'][0]
                items.append(obj)
    attr = json.loads((base/'approaches.geojson').read_text())['attribution']
    layer = dict(type='FeatureCollection',name='additional observations',calibration=cal,
                 attribution=attr,features=items)
    (base/'context.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))


def symbol(im,xy,kind,place):
    if kind in (LINK,SHORT):
        x,y = xy
        cv2.rectangle(im,(x-7,y-7),(x+7,y+7),DARK,4,16)
        cv2.rectangle(im,(x-7,y-7),(x+7,y+7),FILL[place],2,16)
    elif kind==SIDE:
        cv2.circle(im,xy,8,DARK,4,16)
        cv2.circle(im,xy,8,FILL[place],2,16)
    else:
        point(im,xy,place)


def frame(raw,mat,stamp,obs,curves,early,progress):
    im = np.full((CONTEXT_VIDEO_HEIGHT,CONTEXT_VIDEO_WIDTH,3),BG,np.uint8)
    road = cv2.warpPerspective(raw,S@T@mat,(W,H))
    overlay = road.copy()
    for curve in curves:
        dashed(overlay,curve,INK,8,1)
    cv2.addWeighted(overlay,.65,road,.35,0,road)
    for r in obs.itertuples():
        symbol(road,(round(r.x),round(r.y)),r.kind,r.place)
    im[118:343] = road[170:395,:1600]
    im[403:823,:1152] = cv2.resize(road[38:388,W-960:],(1152,420),interpolation=cv2.INTER_CUBIC)
    for y in [70,366,862]:
        cv2.line(im,(0,y),(CONTEXT_VIDEO_WIDTH,y),BAR,1)
    labels = [text(24,34,'Unmarked approaches',30,INK,bold=True),
              text(438,35,'Earlier traffic' if early else 'Main replay',23,SUBTLE),
              text(1576,35,f'{stamp/FPS:05.1f} s     /     Frame {stamp}',22,INK,'rm',True),
              text(1196,425,'Centre positions',25,INK,bold=True),
              text(1196,635,'Additional evidence',25,INK,bold=True)]
    def figures(key,desc,y,right):
        q = obs[obs.link.eq(key)]
        title = q.place.ne('').sum()
        labels.extend([text(24,y,desc,21,INK,bold=True),
                       text(right,y,f'{title} of {len(q)} with side evidence',19,SUBTLE,'rm')])
    figures('NW-W','NW outbound   \u2190',94,1574)
    figures('SE-E','SE outbound   \u2192',384,1128)
    figures('SE-W','SE inbound   \u2190',842,1128)
    for j,(where,s) in enumerate([('median','Median side'),('outer','Outer side'),('','Unassigned')]):
        y = 480+40*j
        point(im,(1206,y),where,2)
        labels.append(text(1237,y,s,21,FILL[where]))
    cv2.line(im,(1196,597),(1570,597),BAR,1)
    rows = [(SHORT,'Short tracklet')] if early else [(LINK,'Recovered link'),(SIDE,'Outer edge')]
    for i,(kind,desc) in enumerate(rows):
        y = 688+45*i
        symbol(im,(1207,y),kind,'outer')
        labels.extend([text(1237,y,desc,21,INK),text(1569,y,str(obs.kind.eq(kind).sum()),23,INK,'rm',True)])
    labels.extend([text(1196,784,'Side evidence only',19,SUBTLE),
                   text(1196,812,'Not painted lanes',19,SUBTLE)])
    titles(im,labels)
    cv2.line(im,(0,CONTEXT_VIDEO_HEIGHT-5),(round(progress*CONTEXT_VIDEO_WIDTH),CONTEXT_VIDEO_HEIGHT-5),FILL['median'],3)
    return im


def context_video_main(preview):
    e,k,stride = context_video_layers()
    context(e,k,stride)
    arms = k[k.basis.isin(['streams','geometry'])].link.unique()
    curves = [np.int32(np.rint(p)) for key,p in border().items() if type(key)==tuple and key[0] in arms]
    mats = {**matrices(),**stabilization()}
    writer = None if preview else movie(base/'edge-replay.mp4',CONTEXT_VIDEO_WIDTH,CONTEXT_VIDEO_HEIGHT,stride)
    try:
        for table,early in [(e,True),(k,False)]:
            frames = sorted(table.source_frame.unique())
            if not np.all(np.diff(frames)==stride):
                raise ValueError('Timeline gap')
            samples = frames if not preview else [frames[len(frames)//2],frames[-1]]
            groups = dict(tuple(table[table.link.isin(arms)].groupby('source_frame')))
            for f,raw in images(samples):
                pane = frame(raw,mats[f],f,groups[f],curves,early,(frames.index(f)+1)/len(frames))
                if preview:
                    save(base/f'edge-{f}.jpg',pane)
                else:
                    writer.stdin.write(pane.tobytes())
            print('Samples',len(samples),flush=True)
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait():
                raise IOError('Video encoder failed')


def run_approach_context_video():
    cv2.setNumThreads(2)
    context_video_main('--preview' in sys.argv)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "approach_paths": run_approach_paths,
        "approach_context": run_approach_context,
        "approach_verify": run_approach_verify,
        "approach_edges": run_approach_edges,
        "approach_video": run_approach_video,
        "approach_context_video": run_approach_context_video,
    })
