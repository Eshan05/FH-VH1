"""Two-ended short-range recovery at stops. Inputs: reviewed positions + original video."""
from collections import defaultdict
from types import SimpleNamespace

from continuity_source import cv2, np, pd, out, clips, stride, images, window
from continuity_reviewed import trial as reviewed
from continuity_pixels import R, SIDE, witness, peak
from continuity_links import PPM, exclusive
from approach_views import transform

trial = out/'dwell'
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
    from junction_motion import flow_points,continue_flow,displacement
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


def run():
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    parts,detail = [],[]
    for c in clips():
        report,table = trial/f'tests-{c.name}.csv',trial/f'samples-{c.name}.csv'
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
    q.to_csv(trial/'decisions.csv',index=False)
    pd.concat(detail,ignore_index=True).to_csv(trial/'samples.csv',index=False)


if __name__=='__main__':
    run()
