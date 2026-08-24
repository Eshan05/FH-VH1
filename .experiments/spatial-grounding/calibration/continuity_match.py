"""Continuity match. See README.md for study names."""

from continuity_base import out, primary, clips, stride, pd, np, report, check, control, qualified, movements, links_Path as Path, choices, test, exclusive, combine, cv2, images, window, PPM, read, assign_pieces
from collections import defaultdict
import sys

# --- continuity_motion ---
# Frozen motion comparison plus midpoint splits and nearest-family counterexamples.


trial = out/'motion'


def controls(t,gaps=(0,1,3,5,8,12)):
    pieces = {}
    for k,g in t.sort_values(['track_id','source_frame']).groupby('piece'):
        if len(g)<5:
            continue
        assert g.track_id.nunique()==1 and g.source_frame.diff().dropna().eq(stride).all()
        pieces[k] = Path(int(g.track_id.iat[0]),g.class_name.eq('motorcycle').all(),
                         g.source_frame.to_numpy(),g[['x','y']].to_numpy())
    right = {}
    for path in pieces.values():
        for i in range(len(path.times)-4):
            key = path.times[i],path.small
            q = Path(path.tag,path.small,path.times[i:i+5],path.xy[i:i+5])
            right.setdefault(key,[]).append(q)
    for p in pieces.values():
        for gap in gaps:
            if len(p.times)<10+gap:
                continue
            i = (len(p.times)-gap)//2
            end = i+gap
            a = Path(p.tag,p.small,p.times[i-5:i],p.xy[i-5:i])
            opts = right[p.times[end],p.small]
            b, = [q for q in opts if q.tag==p.tag]
            other = [q for q in opts if q.tag!=p.tag]
            subjects = [('same',b)]
            if other:
                subjects.append(('swap',min(other,key=lambda o:np.linalg.norm(o.xy[0]-b.xy[0]))))
            for kind,c in subjects:
                result = test(a,c)
                yield dict(gap=gap,kind=kind,small=p.small,a=p.tag,b=c.tag,end=a.end,start=c.start,
                        truth_distance=np.linalg.norm(b.xy[0]-c.xy[0]),motion=result is not None)


def main():
    trial.mkdir(exist_ok=True)
    labels,decisions,tests,refs,changed = [],[],[],[],[]
    for clip in clips():
        df = control(clip,'boxes')
        options = pd.DataFrame(choices(df))
        chosen = exclusive(options)
        if len(options):
            options['unique'] = options.index.isin(chosen.index)
            decisions.append(options.assign(clip=clip.name))
        data = combine(df,chosen)
        data.to_csv(trial/f'input-{clip.name}.csv',index=False)
        labels.extend(check(clip,data,'motion'))
        refs.extend(qualified(clip,df))
        changed.extend(qualified(clip,data))
        print('Clip, proposals, unambiguous, shared rows:',clip.name,len(options),len(chosen),len(df)-len(data),flush=True)
        if clip.name!=primary:
            tests.extend(dict(clip=clip.name,**q) for q in controls(df))
    pd.concat(decisions,ignore_index=True).to_csv(trial/'links.csv',index=False)
    pairs = pd.DataFrame(tests)
    pairs.to_csv(trial/'controls.csv',index=False)
    print(pairs.groupby(['kind','gap']).motion.agg(['size','sum']))
    report(labels,trial)
    movements(refs,changed,trial)


def run_continuity_motion():
    main()


# --- continuity_order ---
# Resolve only unambiguous, time-ordered fragments; never use the visual labels.

motion = trial


order_trial = out/'ordered'
MAX_MISSING = 8


def ordered(q):
    if q.empty:
        return q
    short = q[q.steps.le(MAX_MISSING+1)]
    lookup = {(row.a,row.b):row.cut for row in short.itertuples()}
    followers = {}
    for a,b in lookup:
        followers.setdefault(a,set()).add(b)
    usable = []
    for a,b in zip(short.a,short.b):
        direct = not any((mid,b) in lookup and lookup[a,mid]<lookup[mid,b]
                         for mid in followers[a])
        usable.append(direct)
    keep = short.loc[usable]
    overlap = exclusive(keep[keep.steps.le(0)])
    rest = keep[keep.steps.gt(0)&~keep.a.isin(overlap.a)&~keep.b.isin(overlap.b)]
    return pd.concat([overlap,exclusive(rest)]).sort_index()


def assess(select,directory,mode):
    directory.mkdir(exist_ok=True,parents=True)
    data = pd.read_csv(motion/'links.csv')
    labels,records,before,after = [],[],[],[]
    for clip in clips():
        src = control(clip,'boxes')
        q = data[data['clip'].eq(clip.name)].copy()
        chosen = select(clip,q)
        records.append(q.assign(accepted=q.index.isin(chosen.index)))
        t = combine(src,chosen)
        t.to_csv(directory/f'input-{clip.name}.csv',index=False)
        labels.extend(check(clip,t,mode))
        before.extend(qualified(clip,src))
        after.extend(qualified(clip,t))
    result = pd.concat(records)
    result.to_csv(directory/'links.csv',index=False)
    print(result.groupby('clip').accepted.agg(['size','sum']))
    report(labels,directory)
    movements(before,after,directory)


def run_continuity_order():
    assess(lambda _clip,q:ordered(q),order_trial,'ordered')
    checks = pd.DataFrame([dict(clip=c.name,**item) for c in clips('other')
                           for item in controls(control(c,'boxes'),range(MAX_MISSING+1))])
    checks.to_csv(order_trial/'controls.csv',index=False)
    print(checks.groupby(['kind','gap']).motion.agg(['size','sum']))
    print(checks[checks.motion&checks.kind.eq('swap')].head(12).to_string(index=False))


# --- continuity_pixels ---
# Two-way image support on the actual source video, not the review JPEGs.


motion = trial
order = order_trial


pixels_trial = out/'appearance'
R = 48
SIDE = 2*R+1


def examples(clip,t):
    edges = pd.read_csv(motion/'links.csv')
    g = edges[edges['clip'].eq(clip.name)].copy()
    g['kind'] = 'natural'
    g['gap'] = g.steps-1
    g['ref'] = g.index
    checks = pd.concat([pd.read_csv(order/'controls.csv'),pd.read_csv(motion/'controls.csv')])
    checks = checks[(checks['clip']==clip.name)&checks.motion].drop_duplicates()
    checks['cut'] = checks.end
    checks['ref'] = -1
    q = pd.concat([g,checks],ignore_index=True)
    index = {tag:p.source_frame.to_numpy() for tag,p in t.groupby('track_id')}
    for z in q.itertuples():
        # The last/first points that would survive the switch. Never use
        # the hidden sample itself, or an image from both sides at one time.
        a,b = index[z.a],index[z.b]
        left = [(z.a,int(f)) for f in a[a<=z.cut][-3:]]
        right = [(z.b,int(f)) for f in b[b>=max(z.cut+stride,z.start)][:3]]
        if not left or not right or left[-1][1]>=right[0][1]:
            raise ValueError('Invalid image comparison')
        if z.kind!='natural' and (left[-1][1]!=z.end or right[0][1]!=z.start):
            raise ValueError('Counterexample leaked into the visible portion')
        yield z,left,right


def patches(clip,t,todo):
    index = t.set_index(['track_id','source_frame'])
    keys = {key for _,left,right in todo for key in left+right}
    by_frame = defaultdict(list)
    for tag,f in keys:
        x,y = index.loc[(tag,f),['x','y']].to_numpy(dtype=float)
        by_frame[f].append((tag,x,y))
    found = {}
    for f,img in images(by_frame):
        mat = clip.matrix(f)
        for tag,x,y in by_frame[f]:
            found[tag,f] = cv2.warpPerspective(img,window(x-R,y-R)@mat,(SIDE,SIDE))
    return found


def peak(a,b,r,offset=(0,0)):
    dx,dy = offset
    patch = a[R+dy-r:R+dy+r+1,R+dx-r:R+dx+r+1]
    radius = 12
    more = r+radius
    query = b[R-more:R+more+1,R-more:R+more+1]
    if patch.max()<8 or patch.std()<4:
        return 0.,0.,(0,0)
    s = cv2.matchTemplate(query,patch,cv2.TM_CCOEFF_NORMED)
    _,score,_,(u,v) = cv2.minMaxLoc(s)
    s[max(v-4,0):v+5,max(u-4,0):u+5] = -1
    return score,score-float(s.max()),(u-radius,v-radius)


def witness(before,after,r):
    # Comparison is local to each pair. All thresholds except the search
    # radius were used by the earlier image evidence check.
    f,margin,offset = peak(before,after,r)
    if f<.8 or margin<.06:
        return f,False
    b,m,o = peak(after,before,r,offset)
    return min(f,b),b>=.8 and m>=.06 and np.hypot(*o)<=1


def evidence(a,b,small):
    n = 12 if small else 20
    peaks,verified = [],[]
    for i,p in enumerate(a):
        for j,s in enumerate(b):
            score,hit = witness(p,s,n)
            peaks.append(score)
            if hit:
                verified.append((i,j))
    support = any(i!=k and j!=m for i,j in verified for k,m in verified)
    return dict(strong=max(peaks),median=np.median(peaks),votes=len(verified),
                distinct=support)


def compute():
    cv2.setNumThreads(2)
    pixels_trial.mkdir(parents=True,exist_ok=True)
    for clip in clips():
        final = pixels_trial/f'matches-{clip.name}.csv'
        if final.exists():
            print('Already measured',clip.name,flush=True)
            continue
        t = control(clip,'boxes')
        todo = list(examples(clip,t))
        samples = patches(clip,t,todo)
        print('Raw patches',clip.name,len(samples),flush=True)
        results,panels = [],[]
        for r,left,right in todo:
            a,b = [samples[k] for k in left],[samples[k] for k in right]
            result = evidence(a,b,r.small)
            results.append(dict(clip=r.clip,a=r.a,b=r.b,end=r.end,start=r.start,ref=r.ref,
                                small=r.small,kind=r.kind,gap=r.gap,**result))
            if r.kind=='natural' or r.kind=='swap':
                panels.append((r.ref,r.a,r.b,r.end,a[0],a[-1],b[0],b[-1]))
        # Lossless crops of proposed junctions for independent review.
        np.save(pixels_trial/f'patches-{clip.name}.npy',np.array([p[4:] for p in panels]))
        pd.DataFrame([p[:4] for p in panels],columns=['ref','a','b','end']).to_csv(
            pixels_trial/f'index-{clip.name}.csv',index=False)
        pd.DataFrame(results).to_csv(final,index=False)
        del samples
    report = pd.concat([pd.read_csv(pixels_trial/f'matches-{c.name}.csv') for c in clips()],ignore_index=True)
    report.to_csv(pixels_trial/'matches.csv',index=False)
    print(report.groupby(['kind','small']).agg(n=('votes','size'),distinct=('distinct','sum'),
          one=('votes',lambda x:(x>0).sum()),median_peak=('strong','median')).round(3))
    print(report[report.kind.eq('swap')].round(2).to_string(index=False))


def run_continuity_pixels():
    compute()


# --- continuity_long ---
# Longer visual restart trial, kept separate from the short association pass.


long_trial = out/'long'
LOW,HIGH = 6,16
GALLERY = 7


def side(tag,f,xy,left):
    idx = np.arange(len(f))
    if left:
        idx = idx[::-1]
    idx = idx[:GALLERY]
    time = (f[idx]-f[idx[0]])/stride
    idx = idx[abs(time)<=np.arange(len(idx))+1]
    if len(idx)<5:
        return
    j = idx[:5]
    tau = (f[j]-f[j[0]])/stride
    tau -= tau.mean()
    vel = tau@xy[j]/(tau@tau)
    if np.linalg.norm(vel)<1.:
        return
    return (tag,int(f[j[0]]),xy[j[0]],vel,[(tag,int(f[i])) for i in idx])


def compatible(p,q):
    _,a,x,u,_ = p
    _,b,y,v,_ = q
    steps = (b-a)//stride
    if not LOW<=steps-1<=HIGH:
        return
    delta = y-x
    travel = np.linalg.norm(delta)
    if travel<2*PPM:
        return
    # Both observations must be moving toward the same displacement.
    axis = delta/travel
    if min(u@axis/np.linalg.norm(u),v@axis/np.linalg.norm(v))<.8:
        return
    if (u@v)/(np.linalg.norm(u)*np.linalg.norm(v))<.8:
        return
    residual = delta-steps*(u+v)/2
    err = max(np.linalg.norm(delta-steps*u),np.linalg.norm(delta-steps*v))
    if abs(residual@axis)>PPM*(1+.18*(steps-1)) or err>PPM*(1.05+.25*(steps-1)):
        return
    lateral = abs(residual@np.array([-axis[1],axis[0]]))
    if lateral>PPM*(.6+.04*steps):
        return
    return float(err),float(lateral)


def cases(t,split):
    big = t[~t.class_name.eq('motorcycle')]
    at = {f:(q.track_id.values,q[['x','y']].values) for f,q in big.groupby('source_frame')}
    begins = defaultdict(list)
    ends = []
    for _,g in big.groupby('piece' if split else 'track_id'):
        f = g.source_frame.to_numpy()
        xy = g[['x','y']].values
        tag = g.track_id.iat[0]
        if split:
            # Withhold the second-last point immediately before the test gap.
            for gap in range(LOW,HIGH+1):
                i = (len(f)-gap)//2
                if i<8 or len(f)-i-gap<7:
                    continue
                prev = np.r_[i-8:i-2,i-1]
                p = side(tag,f[prev],xy[prev],True)
                ends.append((p,gap,tag))
            for i in range(len(f)-GALLERY+1):
                q = side(tag,f[i:i+GALLERY],xy[i:i+GALLERY],False)
                begins[int(f[i])].append((tag,q))
        else:
            q = side(tag,f,xy,False)
            begins[int(f[0])].append((tag,q))
            p = side(tag,f,xy,True)
            for gap in range(LOW,HIGH+1):
                ends.append((p,gap,None))
    counts = defaultdict(int)
    found = []
    for p,gap,truth in ends:
        if p is None:
            if split:
                counts['same slow source'] += 1
            continue
        a,end,x,_,left = p
        start = end+stride*(gap+1)
        for b,q in begins[start]:
            if not split and a==b:
                continue
            kind = 'natural' if not split else ('same' if b==truth else 'swap')
            counts[kind] += 1
            if q is None:
                continue
            metrics = compatible(p,q)
            if metrics is None:
                continue
            _,_,y,_,right = q
            # For the hidden test discard the source ID over the entire gap.
            # In a natural break neither endpoint is present in this interval.
            clear = True
            for f in range(end+stride,start,stride):
                ids,xy = at.get(f,(np.array([]),np.empty((0,2))))
                pos = x+(y-x)*(f-end)/(start-end)
                if (np.linalg.norm(xy[ids!=a]-pos,axis=1)<=1.5*PPM).any():
                    clear = False
                    break
            item = dict(a=a,b=b,end=end,start=start,gap=gap,kind=kind,
                        err=metrics[0],lateral=metrics[1],clear=clear)
            found.append((item,left,right))
    return found,counts


def gallery(left,right,radius=20):
    # Bipartite matching: three actual images on each side, not one good
    # frame compared to three similar frames from the other side.
    edges = [[] for _ in left]
    peak = 0.
    for i,x in enumerate(left):
        for j,y in enumerate(right):
            score,ok = witness(x,y,radius)
            peak = max(peak,score)
            if ok:
                edges[i].append(j)
    pairs = {}
    def match(i,used):
        for j in edges[i]:
            if j in used:
                continue
            used.add(j)
            if j not in pairs or match(pairs[j],used):
                pairs[j] = i
                return True
        return False
    for i in range(len(left)):
        match(i,set())
    return len(pairs),peak


def collect():
    cv2.setNumThreads(2)
    counts = []
    for clip in clips():
        for split in [False,True]:
            if clip.name==primary and split:
                continue
            t = control(clip,'boxes') if split else read(clip)
            items,stats = cases(t,split)
            print(clip.name,split,dict(stats),'eligible',len(items),flush=True)
            counts.append(dict(clip=clip.name,split=split,**stats))
            target = long_trial/f'{"test" if split else "natural"}-{clip.name}.csv'
            if target.exists():
                continue
            if not items:
                continue
            pieces = []
            frames = patches(clip,t,items)
            lookup = {}
            for r,left,right in items:
                key = (tuple(left),tuple(right))
                if key not in lookup:
                    lookup[key] = gallery([frames[k] for k in left],[frames[k] for k in right])
                hits,peak = lookup[key]
                pieces.append(dict(clip=clip.name,**r,hits=hits,peak=peak))
            del frames
            pd.DataFrame(pieces).to_csv(target,index=False)
    pd.DataFrame(counts).to_csv(long_trial/'counts.csv',index=False)
    for kind in ['natural','test']:
        v = pd.concat([pd.read_csv(name) for name in sorted(long_trial.glob(kind+'-*.csv'))],ignore_index=True)
        v['eligible'] = v.clear & v.hits.ge(3)
        v['selected'] = False
        if kind=='natural':
            for _,g in v[v.eligible].groupby('clip'):
                v.loc[exclusive(g).index,'selected'] = True
        v.to_csv(long_trial/(kind+'.csv'),index=False)
        print(v.groupby('kind').agg(motion=('a','size'),clear=('clear','sum'),agree=('eligible','sum'),
                                    selected=('selected','sum')))
        print(v[v.selected | (v.kind.eq('swap')&v.hits.gt(0))].head(20).round(2).to_string(index=False))


def relabel(t,pairs):
    parent = dict(zip(pairs.b,pairs.a,strict=True))
    if len(parent)!=len(pairs) or pairs.a.duplicated().any():
        raise ValueError('Non-exclusive link')
    def root(i):
        seen = set()
        while i in parent:
            if i in seen:
                raise ValueError('Cyclic link')
            seen.add(i)
            i = parent[i]
        return i
    return assign_pieces(t.assign(track_id=t.track_id.map({i:root(i) for i in t.track_id.unique()})))


def analyze(directory=long_trial):
    links = pd.read_csv(directory/'natural.csv')
    guards = pd.read_csv(directory/'test.csv')
    if guards[guards.kind.eq('swap') & guards.eligible].shape[0]:
        raise ValueError('A wrong successor passed; keep as a failed trial')
    before,after,labels = [],[],[]
    for c in clips():
        t = read(c)
        q = relabel(t,links[links['clip'].eq(c.name)&links.selected])
        q.to_csv(directory/f'input-{c.name}.csv',index=False)
        before.extend(qualified(c,t))
        after.extend(qualified(c,q))
        labels.extend(check(c,q,directory.name))
    report(labels,directory)
    movements(before,after,directory)


def run_continuity_long():
    long_trial.mkdir(exist_ok=True)
    if 'collect' in sys.argv:
        collect()
    if 'score' in sys.argv:
        analyze()


# --- continuity_spaced ---
# Sample at distinct positions rather than collecting many views of a queue.
basic = long_trial


spaced_trial = basic.parent/'spaced'


def spaced(points,tag,f,before,split):
    t = points[tag]
    r = t[(t.source_frame-f).abs()<=40*stride]
    if before:
        r = r[r.source_frame.le(f)].iloc[::-1]
        if split:
            r = r[r.source_frame.ne(f-stride)]
    else:
        r = r[r.source_frame.ge(f)]
    if split:
        # Never carry evidence through another source piece in a hidden test.
        r = r[r.piece.eq(r.piece.iloc[0])]
    keys = []
    last = None
    for z in r.itertuples():
        xy = np.array([z.x,z.y])
        if last is None or np.linalg.norm(xy-last)>=PPM:
            keys.append((tag,z.source_frame))
            last = xy
        if len(keys)==GALLERY:
            break
    if not keys or keys[0][1]!=f:
        raise ValueError('Missing first sample')
    return keys


def run(kind):
    table = pd.read_csv(basic/f'{kind}.csv')
    split = kind=='test'
    rows = []
    for number,part in table.groupby('clip'):
        c = next(clips(int(number)))
        dest = spaced_trial/f'{kind}-{number}.csv'
        if dest.exists():
            rows.append(pd.read_csv(dest))
            continue
        t = control(c,'boxes') if split else read(c)
        groups = dict(tuple(t.groupby('track_id')))
        todo = [(r,spaced(groups,r.a,r.end,True,split),spaced(groups,r.b,r.start,False,split))
                for r in part.itertuples()]
        samples = patches(c,t,todo)
        results = []
        for z,left,right in todo:
            if max(f for _,f in left)!=z.end or min(f for _,f in right)!=z.start:
                raise ValueError('Gap exposed')
            n,peak = gallery([samples[k] for k in left],[samples[k] for k in right])
            results.append(dict(clip=number,a=z.a,b=z.b,end=z.end,start=z.start,
                     spaced=n,best=peak,left=' '.join(str(f) for _,f in left),
                     right=' '.join(str(f) for _,f in right)))
        del samples
        v = pd.DataFrame(results)
        v.to_csv(dest,index=False)
        print(kind,number,len(v),flush=True)
        rows.append(v)
    q = table.merge(pd.concat(rows),on=['clip','a','b','end','start'],validate='one_to_one')
    q['improved'] = q.spaced.ge(3)&~q.hits.ge(3)
    q['eligible'] = q.clear&(q.hits.ge(3)|q.spaced.ge(3))
    q['selected'] = False
    if not split:
        for _,p in q[q.eligible].groupby('clip'):
            q.loc[exclusive(p).index,'selected'] = True
    q.to_csv(spaced_trial/f'{kind}.csv',index=False)
    print(q.groupby('kind').agg(n=('a','size'),eligible=('eligible','sum'),improved=('improved','sum')))
    print(q[~q.kind.eq('same')][['a','b','kind','hits','spaced','peak','best','clear']].round(2))


def run_continuity_spaced():
    cv2.setNumThreads(2)
    spaced_trial.mkdir(exist_ok=True)
    run('natural')
    run('test')
    analyze(spaced_trial)


# --- continuity_stop ---
# Rider restarts in slow queues. No hidden labels or inferred detector centres.


stop_trial = out/'stops'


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


def stop_assess(c,hidden):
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


def stop_run():
    stop_trial.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    tables,counts = [],[]
    for c in clips():
        for test in [False,True]:
            if c.name==primary and test:
                continue
            target = stop_trial/f'{"controls" if test else "choices"}-{c.name}.csv'
            summary = target.with_suffix('.counts.csv')
            if target.exists() and summary.exists():
                data = pd.read_csv(target)
                count = pd.read_csv(summary).iloc[0].to_dict()
            else:
                data,count = stop_assess(c,test)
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
    pd.DataFrame(counts).to_csv(stop_trial/'counts.csv',index=False)
    result = pd.concat(tables,ignore_index=True)
    result.to_csv(stop_trial/'links.csv',index=False)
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
        q.to_csv(stop_trial/f'input-{c.name}.csv',index=False)
        before.extend(qualified(c,t))
        after.extend(qualified(c,q))
        labels.extend(check(c,q,'stops'))
    report(labels,stop_trial)
    movements(before,after,stop_trial)


def run_continuity_stop():
    stop_run()


# --- continuity_neighbours ---
# Check a visual restart against other actual traffic, not a lane prediction.


neighbours_trial = out/'neighbours'


def order_witnesses(at,left,right,excluded):
    delta = right-left
    if np.linalg.norm(delta)<2*PPM:
        return None,None
    axis = delta/np.linalg.norm(delta)
    normal = np.array([-axis[1],axis[0]])
    pairs = []
    for (ids,points,pieces),centre in zip(at,(left,right),strict=True):
        longitudinal = (points-centre)@axis
        lateral = (points-centre)@normal
        mask = ((np.abs(lateral)<=PPM)&(np.abs(longitudinal)>=2*PPM)&
                (np.abs(longitudinal)<=12*PPM)&~np.isin(ids,excluded))
        def closest(sign):
            indices = np.flatnonzero(mask & (sign*longitudinal>0))
            if not len(indices):
                return
            i = indices[np.abs(longitudinal[indices]).argmin()]
            return int(ids[i]),int(pieces[i])
        pairs.append((closest(1),closest(-1)))
    # A piece never carries over a missing sample. A common ID number
    # on two different pieces is not a witness.
    return tuple(a[0] if a and a==b else None for a,b in zip(*pairs))


def neighbours_check(c,kind,w):
    t = read(c) if kind=='natural' else control(c,'boxes')
    t = t[t.class_name!='motorcycle']
    by_time = {f:(g.track_id.values,g[['x','y']].values,g.piece.values) for f,g in t.groupby('source_frame')}
    point = {(p.track_id,p.source_frame):np.array([p.x,p.y]) for p in t.itertuples()}
    keys = ['clip','a','end','start']
    paired = w[~w.kind.eq('nearest')].merge(w[w.kind.eq('nearest')],on=keys,
              suffixes=('','_alt'),validate='one_to_one')
    if 2*len(paired)!=len(w):
        raise ValueError('Need paired controls')
    rows = []
    for z in paired.itertuples():
        times = [by_time[z.end],by_time[z.start]]
        excluded = [z.a,z.b,z.b_alt]
        for swap in [False,True]:
            tag,ref = (z.b_alt,z.b) if swap else (z.b,z.b_alt)
            n,m = (z.votes_alt,z.votes) if swap else (z.votes,z.votes_alt)
            margin = z.score-z.score_alt
            if swap:
                margin = -margin
            wide = z.wide_alt if swap else z.wide
            ahead,behind = order_witnesses(times,point[z.a,z.end],point[tag,z.start],excluded)
            visual = n>=3 and wide>=1 and m<3 and margin>=.06
            rows.append(dict(clip=c.name,kind='rival' if swap else z.kind,a=z.a,b=tag,
              end=z.end,start=z.start,opponent=ref,compact=n,wide=wide,rival=m,margin=margin,
              visual=visual,front=ahead,rear=behind,
              corroborated=visual and ahead is not None and behind is not None))
    return rows


def neighbours_run():
    neighbours_trial.mkdir(exist_ok=True)
    results = []
    for kind in ['natural','test']:
        w = pd.read_csv(out/'centres'/f'windows-{kind}.csv')
        for c in clips():
            q = w[w['clip']==c.name]
            if len(q):
                results.extend(neighbours_check(c,kind,q))
    y = pd.DataFrame(results)
    nat = pd.read_csv(out/'centres'/'natural.csv')
    keys = ['clip','a','b','end','start']
    natural = y[y.kind.eq('natural')].merge(nat[keys+['clear']],on=keys,validate='one_to_one')
    if len(natural)!=len(nat):
        raise ValueError('Lost a motion candidate')
    print(y.groupby('kind').agg(n=('a','size'),visual=('visual','sum'),agree=('corroborated','sum')))
    print(natural.round(2).to_string(index=False))
    y.to_csv(neighbours_trial/'tests.csv',index=False)
    if y.loc[y.kind.isin(['rival','swap']),'corroborated'].any() or not y.loc[y.kind.eq('same'),'corroborated'].any():
        print('Insufficient positive support or a wrong match. Not released.')
        return
    natural['selected'] = False
    for _,p in natural[natural.clear&natural.corroborated].groupby('clip'):
        natural.loc[exclusive(p).index,'selected'] = True
    natural.to_csv(neighbours_trial/'decisions.csv',index=False)


def run_continuity_neighbours():
    neighbours_run()


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "continuity_motion": run_continuity_motion,
        "continuity_order": run_continuity_order,
        "continuity_pixels": run_continuity_pixels,
        "continuity_long": run_continuity_long,
        "continuity_spaced": run_continuity_spaced,
        "continuity_stop": run_continuity_stop,
        "continuity_neighbours": run_continuity_neighbours,
    })
