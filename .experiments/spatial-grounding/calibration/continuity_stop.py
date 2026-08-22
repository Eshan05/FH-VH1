"""Rider restarts in slow queues. No hidden labels or inferred detector centres."""
from collections import defaultdict
from continuity_source import out, clips, np, pd, cv2, stride, images, window, primary
from continuity_gaps import read
from continuity_pixels import R, SIDE, peak, evidence, witness
from continuity_links import PPM, exclusive
from continuity_long import relabel
from continuity_order import MAX_MISSING
from continuity_score import control, check, report, qualified, movements

trial = out/'stops'


def events(t,hidden):
    v = t[t.class_name.eq('motorcycle')]
    first,second = [],defaultdict(list)
    for _,g in v.groupby('piece' if hidden else 'track_id'):
        if len(g)<3:
            continue
        tag = int(g.track_id.iloc[0])
        f,p = g.source_frame.to_numpy(),g[['x','y']].values
        if hidden:
            # Test a fresh cut close to the end of each continuous piece.
            for k in range(len(f)-1):
                second[f[k]].append((tag,p[k]))
            for gap in range(MAX_MISSING+1):
                if len(f)<gap+6:
                    break
                j = len(f)-gap-4
                first.append((tag,f[j],p[j],gap))
        else:
            if f[1]-f[0]==stride:
                second[f[0]].append((tag,p[0]))
            if f[-1]-f[-2]==stride:
                first.extend((tag,f[-1],p[-1],i) for i in range(MAX_MISSING+1))
    cases,totals = [],defaultdict(int)
    for tag,f,x,gap in first:
        end = f+(gap+1)*stride
        if end not in second:
            continue
        choices = second[end]
        d = np.linalg.norm(np.array([p for _,p in choices])-x,axis=1)
        if hidden:
            totals['same'] += 1
            totals['other'] += len(choices)-1
        else:
            totals['natural'] += len(choices)
        for j in np.flatnonzero(d<=PPM):
            b,y = choices[j]
            kind = ('same' if b==tag else 'other') if hidden else 'natural'
            cases.append(dict(kind=kind,a=tag,b=b,end=f,start=end,gap=gap,
                              x0=x[0],y0=x[1],x1=y[0],y1=y[1],separation=d[j]))
    return cases,totals


def assess(c,hidden):
    t = control(c,'boxes') if hidden else read(c)
    at = {f:(g.track_id.values,g[['x','y']].values)
          for f,g in t[t.class_name.eq('motorcycle')].groupby('source_frame')}
    points = {(int(p.track_id),p.source_frame):(p.x,p.y) for p in
              t[t.class_name.eq('motorcycle')].itertuples()}
    cases,counts = events(t,hidden)
    requests = defaultdict(set)
    for z in cases:
        for tag,f in [(z['a'],z['end']-stride),(z['a'],z['end']),
                      (z['b'],z['start']),(z['b'],z['start']+stride)]:
            requests[f].add(points[tag,f])
        z['x'] = (z['x0']+z['x1'])/2
        z['y'] = (z['y0']+z['y1'])/2
        for f in range(z['end']+stride,z['start'],stride):
            requests[f].add((z['x'],z['y']))
    print(c.name,hidden,dict(counts),len(cases),'windows',sum(map(len,requests.values())),flush=True)
    crops = {}
    for f,raw in images(requests):
        mat = c.matrix(f)
        for x,y in requests[f]:
            crops[f,x,y] = cv2.warpPerspective(raw,window(x-R,y-R)@mat,(SIDE,SIDE))
    for z in cases:
        begin,finish = z['end'],z['start']
        p = [crops[f,*points[z['a'],f]] for f in (begin-stride,begin)]
        q = [crops[f,*points[z['b'],f]] for f in (finish,finish+stride)]
        valid = evidence(p,q,True)
        z.update(valid)
        z['status'] = 'different appearance'
        if not valid['distinct']:
            continue
        z['status'] = 'supported'
        for f in range(begin+stride,finish,stride):
            im = crops[f,z['x'],z['y']]
            a,b = p[-1],q[0]
            if not (witness(a,im,12)[1] and witness(b,im,12)[1]):
                z['status'] = 'image missing'
                break
            u,v = np.array([peak(y,im,12)[2] for y in (a,b)])
            if np.linalg.norm(u-v)>4:
                z['status'] = 'different locations'
                break
            pos = np.array([z['x'],z['y']])+(u+v)/2
            ids,xy = at.get(f,(np.array([]),np.empty((0,2))))
            # In the swap control the original ID must still be hidden.
            if np.any(np.linalg.norm(xy[ids!=z['a']]-pos,axis=1)<=PPM/2):
                z['status'] = 'competing rider'
                break
    return pd.DataFrame(cases).assign(clip=c.name),dict(clip=c.name,test=hidden,**counts)


def select(t,q):
    items = exclusive(q[q.status.eq('supported')])
    if items.empty:
        return items
    v = relabel(t,items)
    p = v.groupby('track_id')[['x','y']]
    span = p.max()-p.min()
    moving = span.index[np.hypot(span.x,span.y)>=2*PPM]
    tags = set()
    # Use the parent graph, not row order: relabel sorts its result by ID.
    parent = dict(zip(items.b,items.a))
    for a in items.a:
        root = a
        while root in parent:
            root = parent[root]
        if root in moving:
            tags.add(a)
    return items[items.a.isin(tags)]


def run():
    trial.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    tables,counts = [],[]
    for c in clips():
        for test in [False,True]:
            if c.name==primary and test:
                continue
            target = trial/f'{"controls" if test else "choices"}-{c.name}.csv'
            summary = target.with_suffix('.counts.csv')
            if target.exists() and summary.exists():
                data = pd.read_csv(target)
                count = pd.read_csv(summary).iloc[0].to_dict()
            else:
                data,count = assess(c,test)
                if data.empty:
                    data = pd.DataFrame(columns='a b end start gap clip kind status accepted'.split())
                data['accepted'] = False
                if not test and len(data):
                    data.loc[select(read(c),data).index,'accepted'] = True
                data.to_csv(target,index=False)
                pd.DataFrame([count]).to_csv(summary,index=False)
            if len(data):
                tables.append(data)
            counts.append(count)
    pd.DataFrame(counts).to_csv(trial/'counts.csv',index=False)
    result = pd.concat(tables,ignore_index=True)
    result.to_csv(trial/'links.csv',index=False)
    print(pd.crosstab(result.kind,result.status))
    print(result.groupby(['kind','clip']).accepted.sum())
    print(result[(result.kind=='other')&result.status.eq('supported')].head(5))
    if (result.kind.eq('other')&result.status.eq('supported')).any():
        print('Rejected: other riders passed the stationary appearance check. No tracks released.')
        return
    before,after,labels = [],[],[]
    for c in clips():
        t = pd.read_csv(out/'spaced'/f'input-{c.name}.csv')
        q = relabel(t,result[result.accepted&result['clip'].eq(c.name)])
        q.to_csv(trial/f'input-{c.name}.csv',index=False)
        before.extend(qualified(c,t))
        after.extend(qualified(c,q))
        labels.extend(check(c,q,'stops'))
    report(labels,trial)
    movements(before,after,trial)


if __name__=='__main__':
    run()
