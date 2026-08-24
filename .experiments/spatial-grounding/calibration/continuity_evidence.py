"""Continuity evidence. See README.md for study names."""

from continuity_base import clips, out, pd, np, stride, primary, assign_pieces, control, report, qualified, movements, check, cv2, images, window, exclusive, score, proposals, optical, detect
from east_routes import outer, INBOUND, OUTBOUND, section, repo
from approach_views import PPM, transform
from collections import defaultdict
from types import SimpleNamespace
from continuity_match import R, SIDE, witness, peak, neighbours_trial as packed, relabel
import sys
import json
from junction_evidence import family

# --- continuity_final ---
# Detection-backed candidate and separate optical sensitivity check.


trial = out/'measured'
diagnostic = out/'image-supported'


def recoveries():
    parts = []
    for stage in ['gaps','bridge']:
        p = pd.read_csv(out/'optical'/f'{stage}-12.csv')
        if (p.trial.eq('swapped')&(p['pass']|p.verified)).any():
            raise ValueError('A substituted endpoint received credit')
        v = p[p['sample'].eq('gap')&p.trial.eq('actual')].copy()
        if stage=='bridge':
            # Image resemblance alone cannot reunite a long break.
            # Retain a connection only if every missing sample has a box
            # confirmed by both flows and there is no competing assignment.
            q = pd.read_csv(out/'spaced'/'natural.csv')
            chosen = {(r.clip,r.a,r.b) for r in q[q.selected].itertuples()}
            full = {(r.clip,r.track_id,r.next_id) for r in v[v.whole].itertuples()}
            if not chosen<=full:
                raise ValueError('Long join lacks one or more detections')
            v = v[[(r.clip,r.track_id,r.next_id) in chosen for r in v.itertuples()]]
        parts.append(v.assign(stage=stage))
    return pd.concat(parts,ignore_index=True)


def restored(t,r,flow=False):
    # A fresh box is not an inferred track update. Keep both its observed
    # class and the anchor class, and do not invent an original ID for it.
    points = []
    observed = t.assign(source='tracker',stage='',case=np.nan,detector_class='',
                        crop=np.nan,confidence=np.nan,source_delta=np.nan)
    for row in r.to_dict('records'):
        box = row['pass']
        if not (box or (flow and row['verified'])):
            continue
        tag,first,last = row['track_id'],row['first'],row['last']
        anchors = t[t.track_id.eq(tag)&t.source_frame.isin([first,last])]
        if len(anchors)!=2 or not first<row['source_frame']<last:
            raise ValueError('Lacking two observed endpoints')
        x,y = (row['x'],row['y']) if box else (row['cx'],row['cy'])
        points.append(dict(clip=row['clip'],source_frame=row['source_frame'],track_id=tag,x=x,y=y,
                    class_name=anchors.class_name.iloc[0],observed_id=np.nan,original_piece=np.nan,
                    source='detector' if box else 'image motion',stage=row['stage'],case=row['case'],
                    detector_class=row['kind'] if box else '',crop=row['how'] if box else np.nan,
                    confidence=row['score'] if box else np.nan,source_delta=row['delta']))
    q = pd.concat([observed,pd.DataFrame(points)],ignore_index=True) if points else observed
    for p in points:
        near = q[q.source_frame.eq(p['source_frame'])&q.track_id.ne(p['track_id'])]
        if (np.hypot(near.x-p['x'],near.y-p['y'])<=24).any():
            raise ValueError('New observation crowded after combining experiments')
    return assign_pieces(q)


def entries(c,t,routes):
    x = pd.DataFrame(outer(t))
    rows = []
    for z in x.dropna(subset=['upstream']).itertuples():
        f = int(z.upstream)
        q = t[t.track_id.eq(z.track_id)&t.source_frame.ge(f)]
        m = [u for u in routes if u.track==z.track_id and u.origin==INBOUND
             and u.path.source_frame.min()>=f]
        if len(m)>1:
            raise ValueError('Ambiguous exit')
        dest = m[0].destination if m else ''
        last = int(q.source_frame.max())
        stop = 'at cutoff' if last==c.frames[-1] else (
            'ends early' if q.x.max()<section(INBOUND).x.max() else 'ends near junction')
        if not pd.isna(z.downstream):
            stop = 'far exit'
        elif dest=='south':
            stop = 'side turn'
        elif dest=='NW-W':
            stop = 'return'
        elif dest and dest!=OUTBOUND:
            stop = 'other movement'
        missing = (last-f)//stride+1-len(q)
        rows.append(dict(track_id=z.track_id,kind=z.kind,upstream=f,last=last,
                    downstream=z.downstream,observed=len(q),parts=q.piece.nunique(),
                    missing=missing,last_x=q.x.iloc[-1],last_y=q.y.iloc[-1],strict_exit=dest,
                    from_boxes=q.source.eq('detector').sum(),outcome=stop,cutoff=last==c.frames[-1]))
    return pd.DataFrame(rows)


def audit():
    trial.mkdir(exist_ok=True)
    diagnostic.mkdir(exist_ok=True)
    added = recoveries()
    added.to_csv(trial/'provenance.csv',index=False)
    before,after,labels,aux = [],[],[],[]
    for clip in clips():
        data = pd.read_csv(out/'arrival'/f'input-{clip.name}.csv')
        r = added[added['clip'].eq(clip.name)]
        a = restored(data,r)
        b = restored(data,r,True)
        for folder,t,rows in [(trial,a,labels),(diagnostic,b,aux)]:
            t.to_csv(folder/f'input-{clip.name}.csv',index=False)
            rows.extend(check(clip,t,folder.name))
        original = control(clip,'original')
        before.extend(qualified(clip,original))
        moves = qualified(clip,a)
        after.extend(moves)
        if clip.name==primary:
            records = entries(clip,a,moves)
            records.to_csv(trial/'entries.csv',index=False)
            print(records.groupby('outcome').agg(n=('track_id','size'),points=('observed','sum'),
                  gaps=('missing','sum'),filled=('from_boxes','sum'),splits=('parts','sum')))
            print(records[records.outcome.str.startswith('ends')].to_string(index=False))
            print('All detector rows:',a.source.value_counts().to_dict())
    report(labels,trial)
    report(aux,diagnostic)
    movements(before,after,trial)
    details = [dict(clip=p.clip,track_id=p.track,piece=p.piece,origin=p.origin,
                    destination=p.destination,first=p.path.source_frame.iloc[0],
                    last=p.path.source_frame.iloc[-1],samples=len(p.path),
                    from_boxes=p.path.source.eq('detector').sum()) for p in after]
    pd.DataFrame(details).to_csv(trial/'movements.csv',index=False)


def run_continuity_final():
    audit()


# --- continuity_overlap ---
# Audit simultaneous raw footprints. An overlap is not by itself a duplicate.

measured = trial


overlap_trial = out/'overlap'


def cover(a,b):
    left = np.maximum(a[:2],b[:2])
    right = np.minimum(a[2:],b[2:])
    shared = np.prod(np.maximum(right-left,0))
    return float(shared/min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))


def witnesses(c,t):
    for f,g in t.groupby('source_frame'):
        coords = g[['x','y']].values
        raw = c.boxes(f)
        pts = transform(c.matrix(f),(raw[:,:2]+raw[:,2:4])/2)
        distance = np.linalg.norm(pts[:,None]-coords[None,:],axis=2)
        tags = g.track_id.to_numpy()
        labels = g.class_name.to_numpy()
        bike,bus = labels=='motorcycle',labels=='bus'
        four = ~bike
        sep = np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
        # Deliberately broad. Only the classification step can remove a point.
        sizes = np.where(bike,2, np.where(bus,8,4))*PPM
        plausible = ((bike[:,None]&bike[None,:])|(four[:,None]&four[None,:]))
        i,j = np.where(np.triu(plausible&(sep<=np.maximum(sizes[:,None],sizes[None,:])),1))
        idx = {}
        for k in set(i)|set(j):
            kind = raw[:,5]==3 if bike[k] else np.isin(raw[:,5],[2,4,5,6,7])
            options = np.flatnonzero(kind&(distance[:,k]<=12))
            if len(options):
                idx[k] = options[distance[options,k].argmin()]
        for u,v in zip(i,j):
            a,b = idx.get(u),idx.get(v)
            ratio = size = np.nan
            if a is not None and b is not None:
                ratio = cover(raw[a,:4],raw[b,:4])
                area = np.prod(raw[[a,b],2:4]-raw[[a,b],:2],axis=1)
                size = min(area)/max(area)
            yield dict(clip=c.name,a=tags[u],b=tags[v],ca=labels[u],cb=labels[v],
                     f=f,x0=coords[u,0],y0=coords[u,1],x1=coords[v,0],y1=coords[v,1],
                     i=a,j=b,d=sep[u,v],ios=ratio,area_ratio=size)


def survey(t,w):
    by_key = dict(tuple(t.groupby('track_id')))
    for (a,b),p in w.groupby(['a','b']):
        if len(p)<3 or p.ios.max()<.35:
            continue
        u,v = by_key[a],by_key[b]
        both = u.merge(v,on='source_frame')
        dist = np.hypot(both.x_x-both.x_y,both.y_x-both.y_y)
        xy = both[['x_x','y_x']].values
        start,end = [(i.source_frame.min(),i.source_frame.max()) for i in (u,v)]
        inside = (start[0]<=end[0] and start[1]>=end[1]) or (end[0]<=start[0] and end[1]>=start[1])
        yield dict(clip=p['clip'].iat[0],a=a,b=b,ca=u.class_name.mode().iat[0],
                  cb=v.class_name.mode().iat[0],n=len(both),valid=p.ios.count(),matched=p.ios.ge(.5).sum(),
                  n_a=len(u),n_b=len(v),inside=inside,first=both.source_frame.min(),last=both.source_frame.max(),
                  shortest=dist.min(),median=dist.median(),worst=dist.max(),ios=p.ios.median(),
                  area=p.area_ratio.median(),extent=np.linalg.norm(np.ptp(xy,axis=0)))


def run_continuity_overlap():
    overlap_trial.mkdir(exist_ok=True)
    pairs = []
    for c in clips():
        t = pd.read_csv(measured/f'input-{c.name}.csv')
        target = overlap_trial/f'frames-{c.name}.csv'
        if target.exists():
            p = pd.read_csv(target)
        else:
            p = pd.DataFrame(witnesses(c,t))
            p.to_csv(target,index=False)
        pairs.extend(survey(t,p))
    result = pd.DataFrame(pairs)
    result.to_csv(overlap_trial/'pairs.csv',index=False)
    print(result.groupby('clip').size())
    print(result[(result.matched>=2)&(result.valid>=.5*result.n)&(result.ios>.45)].sort_values(
          'matched',ascending=False).head(20).round(2).to_string(index=False))


# --- continuity_reviewed ---
# One simultaneous position per supported co-moving footprint, never an average.

measured = trial


inspection = overlap_trial

reviewed_trial = out/'reviewed'


def simultaneous(t,pairs):
    paths = dict(tuple(t.groupby('track_id')))
    events,decisions = [],[]
    for z in pairs.itertuples():
        if not (z.ca==z.cb and z.ca in ('bus','motorcycle') and
                z.valid>=.8*z.n and z.ios>=.35 and z.area>=.5):
            continue
        large = z.ca=='bus'
        if large:
            if z.worst>6*PPM or z.n<10:
                continue
        elif z.worst>PPM or not z.inside:
            continue
        a,b = paths[z.a],paths[z.b]
        g = a.merge(b,on='source_frame',validate='one_to_one')
        if len(g)!=z.n or len(g)<3:
            raise ValueError('Changed overlap')
        coords = g[['x_x','y_x','x_y','y_y']].to_numpy()
        u,v = np.split(coords[-1]-coords[0],2)
        lengths = np.linalg.norm(u),np.linalg.norm(v)
        if min(lengths)<(4 if large else .5)*PPM or u@v<.8*np.prod(lengths):
            continue
        # Keep an actual centre from the longer observation history. Neither
        # ID is suppressed when it is the only one visible. Their names stay
        # distinct, so alternate choices cannot draw false connecting lines.
        if len(a)==len(b):
            continue
        keep,skip = (z.a,z.b) if len(a)>len(b) else (z.b,z.a)
        decisions.append(dict(clip=z.clip,keep=keep,alternate=skip,kind=z.ca,
              shared=len(g),first=z.first,last=z.last,ios=z.ios,area=z.area,
              farthest=z.worst,cosine=(u@v)/np.prod(lengths)))
        for f in g.source_frame:
            events.append(dict(clip=z.clip,source_frame=f,keep=keep,alternate=skip))
    if not events:
        return t,[],[]
    d = pd.DataFrame(events)
    keys = ['source_frame','track_id']
    times = pd.concat([d[['source_frame',n]].rename(columns={n:'track_id'}) for n in ['keep','alternate']])
    if times.duplicated(keys).any():
        raise ValueError('Three competing labels need review')
    q = t.merge(d.rename(columns={'alternate':'track_id'}),on=['clip',*keys],how='left',validate='one_to_one')
    left = q[q.keep.isna()].drop(columns='keep')
    collisions = q[q.keep.notna()].copy()
    if len(collisions)!=len(events):
        raise ValueError('Lost footprint witness')
    collisions['keep'] = collisions.keep.astype(int)
    return assign_pieces(left),decisions,collisions.to_dict('records')


def run():
    reviewed_trial.mkdir(exist_ok=True)
    pairs = pd.read_csv(inspection/'pairs.csv')
    before,after,labels,summary,points,old = [],[],[],[],[],[]
    for c in clips():
        t = pd.read_csv(measured/f'input-{c.name}.csv')
        v,d,r = simultaneous(t,pairs[pairs['clip']==c.name])
        summary.extend(d)
        points.extend(r)
        v.to_csv(reviewed_trial/f'input-{c.name}.csv',index=False)
        labels.extend(check(c,v,'reviewed'))
        before.extend(qualified(c,t))
        old.extend(qualified(c,control(c,'original')))
        moves = qualified(c,v)
        after.extend(moves)
        if c.name==primary:
            e = entries(c,v,moves)
            pd.testing.assert_frame_equal(e,pd.read_csv(measured/'entries.csv').fillna({'strict_exit':''}),
                                      check_dtype=False,atol=1.e-6,rtol=0)
            e.to_csv(reviewed_trial/'entries.csv',index=False)
    pd.DataFrame(summary).to_csv(reviewed_trial/'footprints.csv',index=False)
    pd.DataFrame(points).to_csv(reviewed_trial/'alternates.csv',index=False)
    print(pd.DataFrame(summary).groupby(['clip','kind']).shared.agg(['size','sum']))
    report(labels,reviewed_trial)
    movements(before,after,reviewed_trial)
    u = pd.read_csv(reviewed_trial/'comparisons.csv')
    if not u.status.eq('same').all() or len(u)!=len(before):
        raise ValueError('Review changed a movement')
    final = reviewed_trial/'against-original'
    final.mkdir(exist_ok=True)
    movements(old,after,final)
    items = [dict(clip=z.clip,track_id=z.track,piece=z.piece,origin=z.origin,
                  destination=z.destination,first=z.path.source_frame.iloc[0],
                  last=z.path.source_frame.iloc[-1],samples=len(z.path),
                  from_boxes=z.path.source.eq('detector').sum()) for z in after]
    pd.DataFrame(items).to_csv(reviewed_trial/'movements.csv',index=False)


def run_continuity_reviewed():
    run()


# --- continuity_dwell ---
# Two-ended short-range recovery at stops. Inputs: reviewed positions + original video.


reviewed = reviewed_trial


dwell_trial = out/'dwell'
DETECT = ['person','bicycle','car','motorcycle','bus','truck','van','tricycle']


def options(c):
    frames = {}
    for f in c.frames:
        a = c.boxes(f)
        xy = transform(c.matrix(f),(a[:,:2]+a[:,2:4])/2)
        frames[f] = pd.DataFrame(dict(x=xy[:,0],y=xy[:,1],rider=a[:,5]==3,
                  confidence=a[:,4],name=[DETECT[int(i)] for i in a[:,5]],box=np.arange(len(a))))
        frames[f] = frames[f][(a[:,5]>=2)&(a[:,4]>=.15)]
    return frames


def distance(g,p):
    return np.hypot(g.x-p.x,g.y-p.y)


def candidates(t,c,boxes):
    by_frame = dict(tuple(t.groupby('source_frame')))
    paths = dict(tuple(t.groupby('track_id')))
    starts = t[t.track_id.isin(k for k,q in paths.items() if len(q)>=3)].drop_duplicates('track_id')
    eof = c.frames[-1]
    seen = set()
    def test(p,q,kind):
        rider = p.rider
        at = by_frame[q.source_frame]
        pool = at[(at.rider==rider)&~at.track_id.isin([p.track_id,q.track_id])]
        group = [(kind,q)]
        if len(pool):
            group.append(('swap',pool.loc[distance(pool,q).idxmin()]))
        for label,b in group:
            key = (label,p.track_id,p.source_frame,b.track_id,b.source_frame)
            if key in seen:
                continue
            seen.add(key)
            yield dict(clip=c.name,kind=label,a=int(p.track_id),b=int(b.track_id),
                       end=int(p.source_frame),start=int(b.source_frame),
                       gap=(int(b.source_frame)-int(p.source_frame))//stride-1,rider=rider,
                       x0=p.x,y0=p.y,x1=b.x,y1=b.y,separation=np.hypot(p.x-b.x,p.y-b.y))

    for i,g in paths.items():
        if len(g)<3:
            continue
        xy = g[['x','y']].values
        spread = np.maximum.accumulate(xy,axis=0)-np.minimum.accumulate(xy,axis=0)
        moved = np.linalg.norm(spread,axis=1)>=2*PPM
        if not moved[-1]:
            continue
        p = g.iloc[-1]
        eligible = starts[(starts.rider==p.rider)&(starts.source_frame-p.source_frame).between(2*stride,51*stride)]
        for q in eligible[distance(eligible,p)<=PPM].itertuples():
            yield from test(p,q,'restart')
        if 2*stride<=eof-p.source_frame<=10*stride:
            opts = boxes[eof]
            opts = opts[opts.rider==p.rider]
            opts = opts[distance(opts,p)<=PPM]
            if len(opts):
                r = opts.loc[opts.confidence.idxmax()]
                yield from test(p,SimpleNamespace(x=r.x,y=r.y,source_frame=eof,track_id=i),'tail')
        for j in np.flatnonzero(g.source_frame.diff().between(2*stride,51*stride)):
            if moved[j-1] and np.linalg.norm(xy[j]-xy[j-1])<=PPM:
                yield from test(g.iloc[j-1],g.iloc[j],'internal')
        for _,b in g.groupby('piece'):
            allowed = moved[g.index.get_indexer(b.index)]
            pts = b[['x','y']].values
            for gap in [1,3,6,8,15,25,40]:
                n = gap+1
                if len(b)<n+6:
                    continue
                k = np.flatnonzero(allowed[:-n]&(np.linalg.norm(pts[n:]-pts[:-n],axis=1)<=PPM))
                k = k[(k>=2)&(k<len(b)-n-2)]
                if len(k):
                    j = k[0]
                    yield from test(b.iloc[j],b.iloc[j+n],'hidden')


def carry(series,sign,rider):
    # No reseeding on intermediate samples. A corner on the background
    # cannot support a restart unless the two estimates agree throughout.
    frames = [cv2.cvtColor(b,cv2.COLOR_BGR2GRAY) for b in series[::sign]]
    n = 9 if rider else 14
    from junction_geometry import flow_points, continue_flow, displacement
    first = flow_points(frames[0],R,R,n,n)
    pos,ok = first.copy(),np.ones(len(first),bool)
    result = [(0.,0.,len(first))]
    for a,b in zip(frames,frames[1:]):
        if ok.any():
            pos[ok],keep = continue_flow(a,b,pos[ok])
            ok[ok] = keep
        result.append(displacement(first,pos,ok))
    return np.asarray(result[::sign])


def measure(z,patches,by_time,boxes):
    times = list(range(z.end,z.start+1,stride))
    l,r = patches
    a,b = carry(l,1,z.rider),carry(r,-1,z.rider)
    a[:,:2] += [z.x0,z.y0]
    b[:,:2] += [z.x1,z.y1]
    radius = 12 if z.rider else 20
    similarity,ok = witness(l[0],r[-1],radius)
    _,_,offset = peak(l[0],r[-1],radius)
    residual = np.linalg.norm(a[:,:2]-b[:,:2]-offset,axis=1)
    count = int(min(a[:,2].min(),b[:,2].min()))
    err = np.linalg.norm(a[:,:2]-b[:,:2],axis=1)
    details = []
    for f,p,q,diff in zip(times,a,b,err,strict=True):
        ids,points = by_time[f]
        other = points[(ids!=z.a)&(ids!=z.b)]
        near = min((np.linalg.norm(other-v[:2],axis=1).min(initial=np.inf) for v in [p,q]))
        row = dict(clip=z.clip,test=z.test,source_frame=f,ax=p[0],ay=p[1],na=p[2],
                   bx=q[0],by=q[1],nb=q[2],delta=diff,near=near,safe=near>max(8.,diff+4))
        if f!=z.end and (f!=z.start or z.kind=='tail') and diff<=6:
            m = boxes[f]
            cand = m[(m.rider==z.rider)&(np.hypot(m.x-p[0],m.y-p[1])<=6)&(np.hypot(m.x-q[0],m.y-q[1])<=6)]
            if len(cand):
                v = cand.loc[cand.confidence.idxmax()]
                sep = np.linalg.norm(other-[v.x,v.y],axis=1).min(initial=np.inf)
                if sep>12 and distance(cand,v).max()<=6:
                    row.update(x=v.x,y=v.y,box=v.box,name=v['name'],confidence=v.confidence,
                               clearance=sep)
        details.append(row)
    physical = count>=4 and (err<=6).all() and all(r['safe'] for r in details)
    trusted = bool(physical and ok and z.separation<=PPM)
    all_measured = all('box' in w for w in (details[1:] if z.kind=='tail' else details[1:-1]))
    return dict(visual=ok,peak=similarity,inliers=count,worst=err.max(),
                dx=offset[0],dy=offset[1],residual=residual.max(),
                near=min(w['near'] for w in details),flow=physical,verified=trusted,
                whole=all_measured),details


def examine(c,builder=candidates):
    t = pd.read_csv(reviewed/f'input-{c.name}.csv')
    t['rider'] = t.class_name.eq('motorcycle')
    by_time = {f:(v.track_id.values,v[['x','y']].values) for f,v in t.groupby('source_frame')}
    boxes = options(c)
    tests = pd.DataFrame(builder(t,c,boxes)).reset_index(names='test')
    print(c.name,tests.kind.value_counts().to_dict(),flush=True)
    active = defaultdict(list)
    for z in tests.itertuples():
        for f in range(z.end,z.start+1,stride):
            active[f].append(z)
    summaries,points = [],[]
    store = {}
    for f,img in images(active):
        mat = c.matrix(f)
        # Same raw crop for identical source locations in paired controls.
        frame = {}
        for z in active[f]:
            chunks = store.setdefault(z.test,([],[]))
            for seq,key in zip(chunks,[(z.x0,z.y0),(z.x1,z.y1)],strict=True):
                if key not in frame:
                    frame[key] = cv2.warpPerspective(img,window(key[0]-R,key[1]-R)@mat,(SIDE,SIDE))
                seq.append(frame[key])
            if f==z.start:
                info,rows = measure(z,store.pop(z.test),by_time,boxes)
                points.extend(rows)
                summaries.append(dict(test=z.test,**info))
    summary = tests.merge(pd.DataFrame(summaries),on='test',validate='one_to_one')
    if len(summary)!=len(tests) or store:
        raise ValueError('Lost test cases')
    return summary,pd.DataFrame(points)


def dwell_run():
    cv2.setNumThreads(2)
    dwell_trial.mkdir(exist_ok=True)
    parts,detail = [],[]
    for c in clips():
        report,table = dwell_trial/f'tests-{c.name}.csv',dwell_trial/f'samples-{c.name}.csv'
        if not report.exists() or not table.exists():
            summary,points = examine(c)
            points.to_csv(table,index=False)
            summary.to_csv(report,index=False)
        parts.append(pd.read_csv(report))
        detail.append(pd.read_csv(table))
    q = pd.concat(parts,ignore_index=True)
    q['selected'] = False
    q['backed'] = q.verified & q.whole
    print(q.groupby('kind').agg(n=('a','size'),visual=('visual','sum'),flow=('flow','sum'),
                            verified=('verified','sum'),detected=('backed','sum')))
    print(q[q.kind.isin(['restart','tail'])][['clip','a','b','kind','gap','peak','inliers','worst',
                          'near','verified','whole']].round(2).to_string(index=False))
    for _,g in q[q.verified & q.kind.eq('restart')].groupby('clip'):
        q.loc[exclusive(g).index,'selected'] = True
    q.loc[q.backed & q.kind.isin(['tail','internal']),'selected'] = True
    if q[q.selected & q.kind.isin(['restart','tail'])].duplicated(['clip','a']).any():
        raise ValueError('Conflicting successors')
    if (q.kind.eq('swap') & q.verified).any():
        print('A substituted endpoint passed. Not releasing this method.')
        q['selected'] = False
    q.to_csv(dwell_trial/'decisions.csv',index=False)
    pd.concat(detail,ignore_index=True).to_csv(dwell_trial/'samples.csv',index=False)


def run_continuity_dwell():
    dwell_run()


# --- continuity_departure ---
# Separate stopped identity checks from camera-boundary detection recovery.
first = dwell_trial

departure_trial = out/'departure'


def stress(t,c,boxes):
    old = pd.read_csv(first/f'tests-{c.name}.csv')
    data = old.loc[:, 'clip':'separation']
    rows = data.to_dict('records')
    known = set(zip(old.a,old.b,old.end,old.start))
    paths = {i:(q.source_frame.values,q[['x','y']].values) for i,q in t.groupby('track_id')}
    at = dict(tuple(t.groupby('source_frame')))
    def travelled(tag,when,xy,before):
        f,p = paths[tag]
        positions = p[f<=when] if before else p[f>=when]
        return np.linalg.norm(positions-xy,axis=1).max(initial=0.)>=2*PPM
    for r in rows:
        r['arrived'] = travelled(r['a'],r['end'],[r['x0'],r['y0']],True)
        r['departed'] = r['kind']!='tail' and travelled(r['b'],r['start'],[r['x1'],r['y1']],False)
        yield r
        if r['kind']=='swap':
            continue
        frame = at[r['start']]
        pool = frame[(frame.rider==r['rider'])&~frame.track_id.isin([r['a'],r['b']])]
        order = np.hypot(pool.x-r['x1'],pool.y-r['y1']).sort_values()
        for p in pool.loc[order.index].itertuples():
            if not travelled(p.track_id,p.source_frame,[p.x,p.y],False):
                continue
            key = (r['a'],p.track_id,r['end'],p.source_frame)
            if key not in known:
                known.add(key)
                yield dict(r,b=p.track_id,kind='moving rival',x1=p.x,y1=p.y,departed=True,
                           separation=np.hypot(p.x-r['x0'],p.y-r['y0']))
            break


def departure_audit():
    parts,detail = [],[]
    for c in clips():
        report,table = departure_trial/f'tests-{c.name}.csv',departure_trial/f'samples-{c.name}.csv'
        if not report.exists() or not table.exists():
            summary,points = examine(c,stress)
            points.to_csv(table,index=False)
            summary.to_csv(report,index=False)
        parts.append(pd.read_csv(report))
        detail.append(pd.read_csv(table))
    q = pd.concat(parts,ignore_index=True)
    p = pd.concat(detail,ignore_index=True)
    keys = ['clip','test']
    # Check the old trials actually ran; never improve by skipping a hard case.
    prior = pd.read_csv(first/'decisions.csv').sort_values(['clip','test'])
    cols = ['clip','kind','a','b','end','start','verified','whole']
    pd.testing.assert_frame_equal(prior[cols].reset_index(drop=True),
        q[~q.kind.eq('moving rival')].sort_values(keys)[cols].reset_index(drop=True))
    q['linked'] = (q.visual & q.arrived & q.departed & q.inliers.ge(4) &
                   q.separation.le(PPM) & q.worst.le(12) & q.residual.le(2) &
                   q.near.gt(12) & q.near.gt(q.worst+4))
    q['series'] = (q.verified & q.arrived & q.whole & q.near.gt(24) & q.worst.le(2) & q.gap.le(9))
    print(q.groupby('kind').agg(n=('a','size'),travel=('departed','sum'),linked=('linked','sum'),
                                series=('series','sum')))
    print(q[q.kind.isin(['restart','tail'])&q.visual][['clip','a','b','gap','near','worst','dx','dy',
                    'residual','linked','series']].round(2).to_string(index=False))
    wrong = q.kind.isin(['swap','moving rival'])
    print('Departing rivals inside radius:',(wrong&q.departed&q.arrived&q.separation.le(PPM)).sum())
    q['selected'] = False
    if q.loc[wrong,'linked'].any():
        print('Withholding all restarts')
    else:
        for _,g in q[q.linked&q.kind.eq('restart')].groupby('clip'):
            q.loc[exclusive(g).index,'selected'] = True
    if q.loc[wrong,'series'].any():
        print('Withholding all series')
    else:
        q.loc[q.series&q.kind.isin(['internal','tail']),'selected'] = True
    if q[q.selected&q.kind.isin(['restart','tail'])].duplicated(['clip','a']).any():
        raise ValueError('More than one successor')
    p.to_csv(departure_trial/'samples.csv',index=False)
    q.to_csv(departure_trial/'decisions.csv',index=False)


def run_continuity_departure():
    cv2.setNumThreads(2)
    departure_trial.mkdir(exist_ok=True)
    departure_audit()


# --- continuity_reobserve ---
# Try the original detector on the new restarts; never use tracked flow as a box.

origin = departure_trial
baseline = reviewed_trial


reobserve_trial = out/'reobserve'


def read(c):
    return pd.read_csv(baseline/f'input-{c.name}.csv')


def tasks():
    q = pd.read_csv(origin/'decisions.csv')
    options = q[q.kind.eq('hidden')&q.linked].copy()
    avoid = set()
    tests = []
    for z in q[q.kind.eq('restart')&q.selected].itertuples():
        tests.append((z,'gap'))
        # Same size family, nearest gap length; prefer a separate clip on ties.
        g = options[(options.rider==z.rider)&~options.a.isin([z.a,z.b])].copy()
        g = g[~g.apply(lambda p:(p['clip'],p.a) in avoid,axis=1)]
        g['difference'] = abs(g.gap-z.gap)
        g['main'] = g['clip']==primary
        p = g.sort_values(['difference','main','clip','a','end']).iloc[0]
        avoid.add((p['clip'],p.a))
        tests.append((next(g.loc[[p.name]].itertuples()),'hidden'))
    frames = {c.name:dict(tuple(read(c).groupby('source_frame'))) for c in clips()}
    rows = []
    for case,(z,kind) in enumerate(tests):
        source = frames[z.clip][z.end]
        f = family(source.loc[source.track_id.eq(z.a),'class_name'].item())
        at = frames[z.clip][z.start]
        others = at[~at.track_id.isin([z.a,z.b])&at.class_name.map(family).eq(f)]
        closest = others.loc[np.hypot(others.x-z.x1,others.y-z.y1).idxmin()]
        for label,tag,x,y in [('actual',z.b,z.x1,z.y1),('swapped',closest.track_id,closest.x,closest.y)]:
            rows.append(dict(clip=z.clip,case=case,sample=kind,trial=label,track_id=z.a,
                 first=z.end,last=z.start,vehicle=f,missing=z.gap,x0=z.x0,y0=z.y0,x1=x,y1=y,
                 next_id=int(tag),test=z.test))
    return pd.DataFrame(rows)


def run_continuity_reobserve():
    cv2.setNumThreads(2)
    reobserve_trial.mkdir(exist_ok=True)
    if not (reobserve_trial/'cases.csv').exists():
        tasks().to_csv(reobserve_trial/'cases.csv',index=False)
    todo = pd.read_csv(reobserve_trial/'cases.csv')
    if 'flow' in sys.argv:
        if not (reobserve_trial/'cached.csv').exists():
            proposals(todo,reobserve_trial)
        if not (reobserve_trial/'carry.csv').exists():
            optical(todo,reobserve_trial)
        score(todo,False,reobserve_trial,12,read)
    if 'retile' in sys.argv:
        if not (reobserve_trial/'proposals.csv').exists():
            detect(reobserve_trial,matrices={f:m for c in clips() for f,m in c.mats.items()})
        score(todo,True,reobserve_trial,12,read)


# --- continuity_traffic ---
# Second evidence layer. Link identities without ever plotting elapsed time as a line.

source = reobserve_trial

stopped = departure_trial


traffic_trial = out/'traffic'


def evidence():
    moving = pd.read_csv(packed/'supplement.csv')
    waits = pd.read_csv(stopped/'decisions.csv')
    cols = ['clip','a','b','end','start','reason']
    links = pd.concat([moving[moving.selected].assign(reason='traffic order')[cols],
           waits[waits.selected & waits.kind.eq('restart')].assign(reason='stopped restart')[cols]],
           ignore_index=True)
    if any(links.duplicated(['clip',col]).any() for col in ['a','b']):
        raise ValueError('Competing associations')
    additions = []
    boxes = pd.read_csv(source/'retile-12-decisions.csv')
    if (boxes['pass'] & boxes.trial.eq('swapped')).any():
        raise ValueError('Detector check accepted a substitute')
    true = boxes[boxes['sample'].eq('gap') & boxes.trial.eq('actual') & boxes['pass']]
    for z in true.itertuples():
        link = links[(links['clip']==z.clip)&links.a.eq(z.track_id)&links.b.eq(z.next_id)]
        if len(link)!=1 or not link.end.item()<z.source_frame<link.start.item():
            raise ValueError('New position has no verified restart')
        additions.append(dict(clip=z.clip,track_id=z.track_id,source_frame=z.source_frame,source='detector',
             stage='reobserve',case=z.case,x=z.x,y=z.y,detector_class=z.kind,crop=z.how,
             box=z.detected,confidence=z.score,source_delta=z.delta))
    positions = pd.read_csv(stopped/'samples.csv')
    for z in waits[waits.selected & waits.kind.isin(['tail','internal'])].itertuples():
        q = positions[(positions['clip']==z.clip)&positions.test.eq(z.test)&positions.box.notna()]
        if q.source_frame.tolist()!=list(range(z.end+stride,z.start+int(z.kind=='tail'),stride)):
            raise ValueError('Partial detection series')
        for r in q.itertuples():
            additions.append(dict(clip=z.clip,track_id=z.a,source_frame=r.source_frame,source='detector',
                stage='series',case=z.test,x=r.x,y=r.y,detector_class=r.name,crop='cache',
                box=int(r.box),confidence=r.confidence,source_delta=r.delta))
    return links,pd.DataFrame(additions)


def combine(t,links,points):
    by_key = t.set_index(['track_id','source_frame'])
    for j in links.itertuples():
        earlier = t.loc[t.track_id.eq(j.a),'source_frame']
        later = t.loc[t.track_id.eq(j.b),'source_frame']
        if earlier.max()!=j.end or later.min()!=j.start or j.end>=j.start:
            raise ValueError('Overlapping or changed endpoints')
    extra = []
    for row in points.to_dict('records'):
        tag = row['track_id']
        basis = t[t.track_id.eq(tag)&t.source_frame.lt(row['source_frame'])].iloc[-1]
        if (tag,row['source_frame']) in by_key.index:
            raise ValueError('Already observed')
        extra.append(dict(row,class_name=basis.class_name,observed_id=np.nan,
                          original_piece=np.nan,piece=-1))  # relabel recomputes all pieces
    if extra:
        t = pd.concat([t,pd.DataFrame(extra)[t.columns]],ignore_index=True)
        for r in extra:
            near = t[t.source_frame.eq(r['source_frame']) & t.track_id.ne(r['track_id'])]
            if np.hypot(near.x-r['x'],near.y-r['y']).le(24).any():
                raise ValueError('Duplicate or conflicting detector centre')
    return relabel(t,links)


def traffic_run(trial=traffic_trial,additional=None):
    from continuity_render import crosswalk
    if (trial/'entries.csv').exists():
        raise FileExistsError(trial)
    trial.mkdir(exist_ok=True)
    links,points = evidence()
    if additional is not None:
        points = pd.concat([points,additional],ignore_index=True)
    print(links.to_string(index=False),flush=True)
    print(points.groupby(['stage','track_id','crop']).size())
    old,before,after,labels,tracks = [],[],[],[],{}
    for c in clips():
        t = read(c)
        original = control(c,'original')
        q = combine(t,links[links['clip']==c.name],points[points['clip']==c.name])
        # Normalise source crop sizes that travelled through numeric-only CSVs.
        q['crop'] = q.crop.astype('string').str.replace(r'\.0$','',regex=True)
        tracks[c.name] = q
        labels.extend(check(c,q,trial.name))
        old.extend(qualified(c,original))
        prior = t if additional is None else pd.read_csv(out/'traffic'/f'input-{c.name}.csv',low_memory=False)
        before.extend(qualified(c,prior))
        moves = qualified(c,q)
        after.extend(moves)
        if c.name==primary:
            e = entries(c,q,moves)
            walk = crosswalk(original,q,e)
            print(e.groupby('outcome').agg(n=('track_id','size'),seen=('observed','sum'),
                        gaps=('missing','sum'),parts=('parts','sum')))
            print(e[e.outcome.str.startswith('ends')].to_string(index=False))
    report(labels,trial)
    for earlier,folder in [(before,trial),(old,trial/'against-original')]:
        folder.mkdir(exist_ok=True)
        movements(earlier,after,folder)
        comparisons = pd.read_csv(folder/'comparisons.csv')
        if (comparisons.status.eq('same').sum()!=len(earlier) or
                not comparisons.status.isin(['same','new']).all()):
            raise ValueError('A prior movement changed')
    if not pd.read_csv(trial/'shared-ids.csv').empty:
        raise ValueError('Marked bodies sharing a label')
    links.to_csv(trial/'links.csv',index=False)
    points.to_csv(trial/'provenance.csv',index=False)
    for number,v in tracks.items():
        v.to_csv(trial/f'input-{number}.csv',index=False)
    items = [dict(clip=z.clip,track_id=z.track,piece=z.piece,origin=z.origin,
                  destination=z.destination,first=z.path.source_frame.iloc[0],
                  last=z.path.source_frame.iloc[-1],samples=len(z.path),
                  from_boxes=z.path.source.eq('detector').sum()) for z in after]
    pd.DataFrame(items).to_csv(trial/'movements.csv',index=False)
    walk.to_csv(trial/'crosswalk.csv',index=False)
    e.to_csv(trial/'entries.csv',index=False)


def run_continuity_traffic():
    traffic_run()


# --- continuity_views ---
# One frozen cohort, all remaining breaks. Test rotated crops in isolation.


views_baseline = traffic_trial


views_trial = out/'views'


def table(c):
    return pd.read_csv(views_baseline/f'input-{c.name}.csv',low_memory=False)


def controls(t,gap,small,travel,used):
    start = t[t.class_name.eq('motorcycle')==small]
    later = start.groupby('piece')[['source_frame','x','y']].shift(-gap-1)
    distance = np.hypot(later.x-start.x,later.y-start.y)
    clear = start.source.eq('tracker') & later.source_frame.notna()
    choices = pd.DataFrame(dict(index=start.index,delta=(distance-travel).abs(),tag=start.track_id))
    return choices[clear & ~choices.tag.isin(used)].sort_values(['delta','index'])


def views_tasks():
    entries = pd.read_csv(views_baseline/'entries.csv')
    data = {c.name:table(c) for c in clips()}
    at = {f:g for t in data.values() for f,g in t.groupby('source_frame')}
    rows,used = [],defaultdict(set)
    def add(sample,tag,a,b,n):
        size = a.class_name=='motorcycle'
        others = at[b.source_frame]
        pool = others[(others.track_id!=a.track_id)&others.class_name.eq('motorcycle').eq(size)]
        alt = pool.loc[np.hypot(pool.x-b.x,pool.y-b.y).idxmin()]
        for label,v in [('actual',b),('swapped',alt)]:
            rows.append(dict(case=n,clip=tag,track_id=a.track_id,first=a.source_frame,last=b.source_frame,
                x0=a.x,y0=a.y,x1=v.x,y1=v.y,next_id=v.track_id,vehicle='motorcycle' if size else 'larger',
                missing=(b.source_frame-a.source_frame)//stride-1,sample=sample,trial=label))
    # Select by observed displacement and family only. Use distinct bodies,
    # not forty windows on a single clean vehicle.
    main = data[primary]
    for r in entries.itertuples():
        g = main[main.track_id.eq(r.track_id)&main.source_frame.ge(r.upstream)]
        for j in np.flatnonzero(g.source_frame.diff().gt(stride)):
            a,b = g.iloc[j-1],g.iloc[j]
            add('gap',primary,a,b,len(rows)//2)
            n = (b.source_frame-a.source_frame)//stride-1
            total = np.hypot(b.x-a.x,b.y-a.y)
            best = []
            for tag,t in data.items():
                if tag==primary:
                    continue
                rank = controls(t,n,a.class_name=='motorcycle',total,used[tag])
                if len(rank):
                    best.append((rank.delta.iloc[0],tag,int(rank.index[0])))
            _,tag,i = min(best)
            u,v = data[tag].loc[i],data[tag].loc[i+n+1]
            if u.piece!=v.piece or u.track_id!=v.track_id:
                raise ValueError('Invalid continuous control')
            used[tag].add(u.track_id)
            add('hidden',tag,u,v,len(rows)//2)
    q = pd.DataFrame(rows)
    if q[q['sample'].eq('gap')&q.trial.eq('actual')].missing.sum()!=entries.missing.sum():
        raise ValueError('Incomplete missing-time audit')
    return q


def tails():
    t = pd.read_csv(views_baseline/'entries.csv')
    eof = next(clips('main')).frames[-1]
    for i,p in enumerate(t[t.outcome.str.startswith('ends')].itertuples(),1):
        yield dict(case=-i,clip=primary,track_id=p.track_id,first=p.last,last=eof+stride,
                   x0=p.last_x,y0=p.last_y,vehicle='motorcycle' if p.kind=='motorcycle' else 'larger',
                   sample='tail',trial='actual')


def inverse(a,k,width=1280):
    # np.rot90 rotates counter-clockwise around the pixel-centre grid.
    p = np.array(a,dtype=float,copy=True)
    for _ in range(k):
        p = np.column_stack([width-1-p[:,1],p[:,0]])
    return p


def observe(todo):
    from video_intelligence import l1
    import torch
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if cfg['backend']!='ednet-trt' or cfg['image_size']!=1280:
        raise ValueError('Expected the frozen detector')
    detector = l1.RoadUserDetector(cfg['backend'],str(repo/cfg['model']),cfg['device'],
                                  cfg['image_size'],cfg['confidence'],cfg['nms_iou'],800,cfg['fp16'])
    lookup = {f:c.matrix(f) for c in clips() for f in c.frames}
    needed = defaultdict(list)
    for z in todo[todo.trial.eq('actual')].itertuples():
        for f in range(z.first+stride,z.last,stride):
            needed[f].append(z)
    done = 0
    detections,counts = [],[]
    for f,img in images(needed):
        mat = lookup[f]
        for z in needed[f]:
            raw = transform(np.linalg.inv(mat),np.array([[z.x0,z.y0]]))[0]
            x,y = np.rint(np.clip(raw-320,0,[img.shape[1]-640,img.shape[0]-640])).astype(int)
            tile = cv2.resize(img[y:y+640,x:x+640],(1280,1280),interpolation=cv2.INTER_LINEAR)
            for k in range(4):
                pred = detector.detect(np.ascontiguousarray(np.rot90(tile,k)),'full',1280,.2,'ownership',[])
                counts.append([z.case,f,k,x,y,len(pred.boxes)])
                if not len(pred.boxes):
                    continue
                mid = (pred.boxes[:,:2]+pred.boxes[:,2:])/2
                xy = transform(mat,(inverse(mid,k)+.5)/2-.5+[x,y])
                for j,(pt,kind,conf) in enumerate(zip(xy,pred.classes,pred.scores,strict=True)):
                    detections.append([z.case,f,k,j,*mid[j],*pt,l1.EDNET_CANONICAL_NAMES[kind],conf])
            done += 1
            if done%25==0:
                print('Observed',done,'sample crops',flush=True)
    pd.DataFrame(counts,columns='case source_frame view left top n'.split()).to_csv(views_trial/'crops.csv',index=False)
    pd.DataFrame(detections,columns='case source_frame view box u v x y name score'.split()).to_csv(
        views_trial/'detections.csv',index=False)


def run_continuity_views():
    cv2.setNumThreads(2)
    views_trial.mkdir(exist_ok=True)
    if not (views_trial/'cases.csv').exists():
        views_tasks().to_csv(views_trial/'cases.csv',index=False)
        pd.DataFrame(tails()).to_csv(views_trial/'tails.csv',index=False)
    cases = pd.read_csv(views_trial/'cases.csv')
    print(cases.groupby(['sample','trial']).missing.agg(['size','sum']))
    if 'flow' in sys.argv and not (views_trial/'carry.csv').exists():
        optical(cases,views_trial)
    if 'crops' in sys.argv and not (views_trial/'detections.csv').exists():
        observe(pd.concat([cases,pd.read_csv(views_trial/'tails.csv')],ignore_index=True))


# --- continuity_result ---
# Add corroborated visible measurements to the linked map; do not change IDs.

result_source = views_trial
result_run = traffic_run

result_trial = out/'result'


def additions():
    results = pd.read_csv(result_source/'decisions.csv')
    vote = results[results['mode'].eq('vote')]
    if vote.loc[vote.trial.eq('swapped'),'accepted'].any():
        raise ValueError('A substituted endpoint received a detection')
    q = vote[vote.accepted].merge(pd.read_csv(result_source/'carry.csv'),
             on=['case','trial','source_frame'],validate='one_to_one')
    q['distance'] = np.maximum(np.hypot(q.x-q.ax,q.y-q.ay),np.hypot(q.x-q.bx,q.y-q.by))
    q['retain'] = q.distance.le(6)
    q.to_csv(result_source/'quality.csv',index=False)
    hidden = q[q['sample'].eq('hidden')&q.retain]
    print('Hidden',len(hidden),'median and max error:',hidden.error.median(),hidden.error.max())
    if hidden.empty or not hidden.error.le(6).all():
        raise ValueError('Position quality outside release guard')
    rows = []
    for z in q[q['sample'].eq('gap')&q.retain].itertuples():
        if z.votes<2 or z.score<.35 or z.clearance<=24 or z.trial!='actual':
            raise ValueError('Incomplete detection evidence')
        rows.append(dict(clip=z.clip,track_id=z.track_id,source_frame=z.source_frame,source='detector',
                 stage='views',case=z.case,x=z.x,y=z.y,detector_class=z.name,crop='640',
                 view=int(z.view),box=int(z.box),confidence=z.score,source_delta=np.hypot(z.ax-z.bx,z.ay-z.by)))
    return pd.DataFrame(rows)


def run_continuity_result():
    if (result_trial/'entries.csv').exists():
        raise FileExistsError(result_trial)
    result_run(result_trial,additions())


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "continuity_final": run_continuity_final,
        "continuity_overlap": run_continuity_overlap,
        "continuity_reviewed": run_continuity_reviewed,
        "continuity_dwell": run_continuity_dwell,
        "continuity_departure": run_continuity_departure,
        "continuity_reobserve": run_continuity_reobserve,
        "continuity_traffic": run_continuity_traffic,
        "continuity_views": run_continuity_views,
        "continuity_result": run_continuity_result,
    })
