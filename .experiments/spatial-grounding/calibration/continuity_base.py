"""Continuity base. See README.md for study names."""

from dataclasses import dataclass
from pathlib import Path
import sys
import json
from east_routes import dest, run, schedule, stride, images, S, T, cv2, np, pd, window, save, repo, check_settings, outer
from junction_evidence import boxes_windows as windows, alignment, collapse, advance, trial as alt5, matches, passages, detect, family, LIMIT
from collections import Counter, defaultdict
from approach_transfer import project
from junction_geometry import cross_sections, WINDOWS, FPS, flow_points, continue_flow, displacement
from approach_views import PPM, register, transform

# --- continuity_source ---
# Inputs shared by independent eastbound experiments. No inference on import.


out = dest/'continuity'
review = out/'inspection'
primary = next(iter(schedule()))
PAD = 120


@dataclass
class Clip:
    name: int
    folder: Path
    frames: list
    mats: dict

    def original(self):
        df = pd.read_csv(self.folder/f'input-{self.name}.csv')
        return df[~df.class_name.isin(['person','bicycle'])].reset_index(drop=True)

    def matrix(self,f):
        return S@T@self.mats[f]

    def boxes(self,f):
        return np.load(self.folder/f'{f}.npy',allow_pickle=False)


def clips(which='all'):
    for folder,number,seq in [(run,primary,schedule()[primary]),*windows()]:
        if which=='other' and number==primary or which=='main' and number!=primary:
            continue
        if isinstance(which,int) and number!=which:
            continue
        if seq!=list(range(seq[0],seq[-1]+1,stride)):
            raise ValueError('Discontinuous source clock')
        mats = alignment(folder)
        yield Clip(number,folder,seq,{f:mats[f] for f in seq})


def view_images(clip):
    # Light, unlabelled review copies for marking by eye only. Do not use
    # JPEGs instead of the original video in motion or appearance trials.
    review.mkdir(exist_ok=True,parents=True)
    frames = [f for f in clip.frames if not (review/f'{f}.jpg').exists()]
    for f,img in images(frames):
        strip = cv2.warpPerspective(img,window(0,-PAD)@clip.matrix(f),(3020,520))
        save(review/f'{f}.jpg',strip)
    print(clip.name,'review frames',len(frames),'of',len(clip.frames),flush=True)


def panel(fs,left,top,w,h,scale=1,cols=1):
    # Left/top are in the same rectified coordinate system as positions.
    dw,dh = round(w*scale),round(h*scale)
    dy,dx = dh+25,dw+46
    board = np.full((((len(fs)+cols-1)//cols)*dy,cols*dx,3),18,'uint8')
    def label(txt,x,y):
        cv2.putText(board,str(txt),(x,y),0,.4,(218,218,219),1,16)
    for i,f in enumerate(fs):
        x0,y0 = i%cols*dx,i//cols*dy
        b = cv2.imread(str(review/f'{f}.jpg'))
        if b is None:
            raise ValueError(f)
        crop = b[top+PAD:top+h+PAD,left:left+w]
        board[y0+25:y0+dy,x0+46:x0+dx] = cv2.resize(crop,(dw,dh),interpolation=cv2.INTER_CUBIC)
        label(f,x0+1,y0+16)
        for x in range(0,w,50 if scale>=.95 else 100):
            u = x0+46+round(x*scale)
            label(left+x,u,y0+15)
            cv2.line(board,(u,y0+17),(u,y0+26),(140,200,250))
            cv2.line(board,(u,y0+dy-4),(u,y0+dy-1),(180,210,250))
        for y in range(0,h,25 if scale>=.95 else 50):
            v = y0+25+round(y*scale)
            label(top+y,x0+4,v+5)
            cv2.line(board,(x0+36,v),(x0+48,v),(185,225,245))
    return board


def run_continuity_source():
    cv2.setNumThreads(2)
    for clip in clips(sys.argv[1]):
        view_images(clip)


# --- continuity_boxes ---
# Replay the previous exact-box trial on the longer clip. No detector run.


trial = out/'boxes'


def assign_pieces(raw):
    t = raw.sort_values(['track_id','source_frame']).reset_index(drop=True)
    if t.duplicated(['source_frame','track_id']).any():
        raise ValueError('Non-exclusive observation')
    t['piece'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
    return t


def play(clip):
    import torch
    from video_intelligence import l1
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    check_settings()
    config = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if config['tracker']!='fasttrack' or config['stride']!=stride:
        raise ValueError('Different tracker')
    expected = pd.read_csv(clip.folder/'tracks.csv')
    original = pd.read_csv(clip.folder/f'input-{clip.name}.csv')
    target = trial/f'input-{clip.name}.csv'
    if target.exists():
        raise FileExistsError(target)
    trial.mkdir(parents=True,exist_ok=True)
    blank = np.zeros((2160,3840,3),np.uint8)
    identical = []
    for reduce in [False,True]:
        tracker = l1.make_tracker(config['tracker'],config['track_high_confidence'],config['confidence'],
                                  config['track_buffer'],config['device'])
        classes,ids,rows = defaultdict(Counter),{},[]
        for f in clip.frames:
            a = clip.boxes(f)
            if reduce:
                a,report = collapse(a)
                identical.extend([[f,*s] for s in report])
            for row in advance(l1,tracker,classes,ids,blank,a):
                rows.append([clip.name,f,*row])
        raw = pd.DataFrame(rows,columns=expected.columns)
        print('Dedup',reduce,'raw',len(raw),'IDs',raw.track_id.nunique(),flush=True)
        if not reduce:
            pd.testing.assert_frame_equal(raw,expected,rtol=0,atol=1.e-8)
            print('All original updates reproduced',flush=True)
    raw.to_csv(trial/'tracks.csv',index=False)
    pd.DataFrame(identical,columns='frame x1 y1 x2 y2 best_class best removed next'.split()).to_csv(
        trial/'duplicates.csv',index=False)
    if raw.track_id.max()>=10000:
        raise ValueError('Rider IDs not isolated')
    motor = project(raw[raw.class_name.ne('motorcycle')],clip.mats).drop(columns='link')
    riders = original[original.track_id.ge(10000)]
    assert riders.class_name.eq('motorcycle').all()
    table = assign_pieces(pd.concat([motor,riders[motor.columns]]))
    if set(table.source_frame)!=set(clip.frames):
        raise ValueError('Missing frame')
    table.to_csv(target,index=False)
    print('Repeated boxes',len(identical),'removed',sum(a[-2] for a in identical))


def run_continuity_boxes():
    play(next(clips('main')))


# --- continuity_score ---
# Position-first reference checks; marks and IDs are never inputs to tracking.


here = Path(__file__).parent


def control(clip,mode):
    if mode=='original':
        return clip.original()
    folder = trial if clip.name==primary else alt5
    g = pd.read_csv(folder/f'input-{clip.name}.csv')
    return g[~g.class_name.isin(['person','bicycle'])].reset_index(drop=True)


def anchors(clip):
    if clip.name==primary:
        for r in pd.read_csv(here/'continuity_marks.csv').itertuples():
            frames = [r.seed,r.one,r.three,r.five]
            for i,(t,d) in enumerate(zip(frames,[0,1,3,5],strict=True)):
                yield r.original,r.appearance,d,t,getattr(r,f'x{d}'),getattr(r,f'y{d}')
    else:
        m = pd.read_csv(here/'continuity_separate.csv')
        for r in m[m['clip'].eq(clip.name)].itertuples():
            for i in range(3):
                yield r.body,r.kind,i,getattr(r,f'f{i}'),getattr(r,f'x{i}'),getattr(r,f'y{i}')


def nearest(g,x,y,tol):
    if not np.isfinite(x+y):
        return None,None,None
    if g is None or g.empty:
        return None,None,0
    d = np.hypot(g.x-x,g.y-y)
    nearest = d.idxmin()
    err = float(d.loc[nearest])
    return (int(g.loc[nearest,'track_id']) if err<=tol else None),err,int((d<=tol).sum())


def check(clip,t,mode):
    table = dict(tuple(t.groupby('source_frame')))
    seq = dict(tuple(t.groupby('track_id')))
    marks = list(anchors(clip))
    for tol in (8,12,16):
        for tag,kind,idx,f,x,y in marks:
            assert f in clip.frames
            actual,err,n = nearest(table.get(f),x,y,tol)
            if idx==0:
                seed,origin = actual,f
                assert seed is not None or np.isfinite(x+y)
            state = ('unlabelled' if n is None else 'missing' if actual is None or seed is None
                     else 'different' if seed!=actual else 'same')
            if idx==0:
                state='seed'
            continuous = False
            if state=='same':
                a = seq[seed].source_frame
                continuous = a.between(origin,f).sum()==1+(f-origin)//stride
            yield dict(mode=mode,clip=clip.name,tol=tol,case=str(tag),kind=kind,index=idx,frame=f,
                       x=x,y=y,seed=seed,actual=actual,err=err,nearby=n,status=state,continuous=continuous)


def report(rows,folder):
    t = pd.DataFrame(rows)
    for col in ['seed','actual','nearby']:
        t[col] = t[col].astype('Int64')
    t['group'] = np.where(t['clip'].eq(primary),'stops','other')
    folder.mkdir(exist_ok=True,parents=True)
    t.to_csv(folder/'landmarks.csv',index=False,float_format='%.4f')
    v = t[~t.status.isin(['seed','unlabelled'])].copy()
    v['matched'] = v.status.eq('same')
    a = v.groupby(['group','mode','tol'])
    s = a.status.value_counts().unstack(fill_value=0)
    s['labelled'] = a.size()
    s['no_gap'] = a.continuous.sum()
    full = v.groupby(['group','mode','tol','clip','case']).matched.all()
    s['all_visible'] = full.groupby(level=[0,1,2]).sum()
    s.to_csv(folder/'pairs.csv')
    print(s.to_string())
    sub = v[(v.tol==12)&(v['group']=='other')]
    specific = sub.groupby(['mode','clip']).status.value_counts().unstack(fill_value=0)
    specific.to_csv(folder/'per-clip.csv')
    print(specific.to_string())
    hits = t[t.tol.eq(12)&t.actual.notna()]
    repeats = hits.groupby(['mode','clip','actual']).case.transform('nunique')>1
    hits[repeats].to_csv(folder/'shared-ids.csv',index=False)
    print('Marks sharing track numbers with other cases:',int(repeats.sum()))


def qualified(clip,t):
    omit = [i for i,(a,b) in enumerate(WINDOWS)
            if clip.frames[0]/FPS<b and clip.frames[-1]/FPS>a]
    if len(omit)>1:
        raise ValueError('Survey overlap')
    q = cross_sections(t,mode='motion',omit_window=omit[0] if omit else None)
    return list(passages(t,q,clip.name))


def movements(before,after,folder):
    entries = []
    for p,q,status,m in matches(before,after):
        z = p or q
        entries.append(dict(clip=int(z.clip),status=status,before=p.track if p else None,
                     after=q.track if q else None,old=p.name if p else '',new=q.name if q else '',
                     begin=z.path.source_frame.iloc[0],end=z.path.source_frame.iloc[-1],**m))
    a = pd.DataFrame(entries)
    a.to_csv(folder/'comparisons.csv',index=False)
    print(pd.crosstab(a['clip'],a.status))
    print(a[~a.status.eq('same')].round(2).head(20).to_string(index=False))


def boxes():
    data = []
    for clip in clips():
        for mode in ['original','boxes']:
            t = control(clip,mode)
            data.extend(check(clip,t,mode))
            if clip.name==primary:
                paths = qualified(clip,t)
                if mode=='original':
                    before = paths
                else:
                    movements(before,paths,trial)
                s = pd.DataFrame(outer(t))
                s.to_csv(trial/f'{mode}-sections.csv',index=False)
                print(mode,'entry, exit, both',s.upstream.notna().sum(),s.downstream.notna().sum(),
                      len(s.dropna()))
    report(data,trial)


def run_continuity_score():
    boxes()


# --- continuity_links ---
# Offline candidate generator. Only sampled positions and their clock enter.


MAX_SKIP = 12


@dataclass
class links_Path:
    tag: int
    small: bool
    times: np.ndarray
    xy: np.ndarray

    @property
    def start(self):
        return int(self.times[0])

    @property
    def end(self):
        return int(self.times[-1])

    def velocity(self,begin):
        times = self.times[:5] if begin else self.times[:-6:-1]
        xy = self.xy[:5] if begin else self.xy[:-6:-1]
        n = 1
        while n<len(times) and abs(times[n]-times[n-1])==stride:
            n += 1
        if n<3:
            return None
        # Fit position to sample index, with no prediction fed back as data.
        t = np.arange(n)-(n-1)/2
        return (1 if begin else -1)*(t@xy[:n])/(t@t)


def paths(data):
    for tag,g in data.sort_values(['track_id','source_frame']).groupby('track_id'):
        if len(g)<3:
            continue
        if g.source_frame.duplicated().any():
            raise ValueError('Repeated timestamp')
        yield links_Path(int(tag),g.class_name.eq('motorcycle').all(),
                   g.source_frame.to_numpy(),g[['x','y']].to_numpy())


def switch(a,b):
    """Choose one cut in shared samples. No duplicated time or synthetic centre."""
    common = np.intersect1d(a.times,b.times)
    options = []
    for t in [b.start-stride,*common]:
        p,q = a.xy[a.times<=t][-3:],b.xy[b.times>t][:3]
        if len(p)<2 or len(q)<2:
            continue
        f = a.times[a.times<=t][-2:]
        g = b.times[b.times>t][:2]
        if not np.all(np.diff(np.r_[f,g])==stride):
            continue
        acc = np.diff(np.vstack([p[-2:],q[:2]]),n=2,axis=0)
        options.append((float(np.linalg.norm(acc)),int(t)))
    if options:
        return min(options)[1]
    return None


def test(a,b,u=None,v=None):
    if (a.small!=b.small or a.start>=b.start or a.end>=b.end or
            b.start-a.end>(MAX_SKIP+1)*stride):
        return
    u = a.velocity(False) if u is None else u
    v = b.velocity(True) if v is None else v
    if u is None or v is None:
        return
    left,right = np.linalg.norm(u),np.linalg.norm(v)
    if min(left,right)<1.0:
        return
    cosine = (u@v)/(left*right)
    if cosine<.8:
        return
    direction = u/left+v/right
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1],direction[0]])
    n = (b.start-a.end)//stride
    shared = 0
    cut = a.end
    if n<=0:
        if not a.small:
            return
        times,i,j = np.intersect1d(a.times,b.times,return_indices=True)
        shared = len(times)
        if not shared:
            return
        delta = b.xy[j]-a.xy[i]
        along = np.abs(delta@direction).max()
        across = np.abs(delta@normal).max()
        err = np.linalg.norm(delta,axis=1).max()
        if err>1.25*PPM or across>.4*PPM:
            return
        cut = switch(a,b)
        if cut is None:
            return
    else:
        delta = b.xy[0]-a.xy[-1]
        residual = delta-n*(u+v)/2
        along,across = abs(residual@direction),abs(residual@normal)
        err = max(np.linalg.norm(delta-n*u),np.linalg.norm(delta-n*v))
        if (along>PPM*(1+.12*(n-1)) or across>PPM*(.40+.02*(n-1)) or
                err>PPM*(1.05+.25*(n-1)) or delta@direction < -PPM*.4):
            return
    return dict(a=a.tag,b=b.tag,small=a.small,end=a.end,start=b.start,
                steps=n,common=shared,cut=cut,along=along,across=across,err=err,cosine=cosine,
                vx=u[0],vy=u[1],wx=v[0],wy=v[1])


def choices(t):
    items = list(paths(t))
    starts = np.array([p.start for p in items])
    ends = np.array([p.end for p in items])
    pos = np.array([p.xy[0] for p in items])
    initial = [p.velocity(True) for p in items]
    for p in items:
        u = p.velocity(False)
        if u is None:
            continue
        mask = ((starts>p.start)&(ends>p.end)&(starts<=p.end+(MAX_SKIP+1)*stride))
        # For overlaps, the start can be arbitrarily far behind the end.
        mask &= (starts<=p.end)|(np.linalg.norm(pos-p.xy[-1],axis=1)<1000)
        for j in np.flatnonzero(mask):
            other = items[j]
            if other.start<=p.end:
                at = p.times.searchsorted(other.start)
                if p.times[at]==other.start and np.linalg.norm(p.xy[at]-pos[j])>1.25*PPM:
                    continue
            info = test(p,other,u,initial[j])
            if info is not None:
                yield info


def exclusive(q):
    # A feasible second partner blocks both directions. No global relabelling
    # to force a decision between two riders when the evidence is insufficient.
    if q.empty:
        return q
    return q[~q.a.duplicated(keep=False)&~q.b.duplicated(keep=False)].copy()


def combine(t,pairs):
    d = t.copy()
    d['observed_id'] = d.track_id
    d['original_piece'] = d.piece
    parent = {r.b:r.a for r in pairs.itertuples()}
    if len(parent)!=len(pairs) or len(set(parent.values()))!=len(pairs):
        raise ValueError('Competing associations')
    lo,hi = {},{}
    for r in pairs.itertuples():
        lo[r.b],hi[r.a] = r.cut,r.cut
    for tag in lo.keys()&hi.keys():
        if lo[tag]>=hi[tag]:
            raise ValueError('Switches reverse within a path')
    keep = (d.source_frame.gt(d.track_id.map(lo).fillna(-np.inf))&
            d.source_frame.le(d.track_id.map(hi).fillna(np.inf)))
    def root(i):
        seen = set()
        while i in parent:
            if i in seen:
                raise ValueError('Association cycle')
            seen.add(i)
            i = parent[i]
        return i
    d.track_id = d.track_id.map({i:root(i) for i in d.track_id.unique()})
    # A hole inside the common interval does not invalidate a real observation
    # in the other fragment. Suppress only surplus positions at the same time.
    duplicate = d.duplicated(['source_frame','track_id'],keep=False)
    d = d[keep|~duplicate].copy()
    if d.duplicated(['source_frame','track_id']).any():
        raise ValueError('Duplicate time in combined trajectory')
    d = d.sort_values(['track_id','source_frame']).reset_index(drop=True)
    d['piece'] = (d.track_id.ne(d.track_id.shift())|d.source_frame.diff().ne(stride)).cumsum()
    return d


# --- continuity_gaps ---
# Measure missing left-entry observations, never draw inferred positions.


source = out/'guarded'
gaps_trial = out/'gaps'
MAX = 5


def read(c):
    return pd.read_csv(source/f'input-{c.name}.csv')


def events(t):
    x = pd.DataFrame(outer(t))
    entrants = t[t.track_id.isin(x[x.upstream.notna()].track_id)]
    spans = entrants.groupby('piece').size()
    n = 0
    for idx,g in entrants.groupby('track_id'):
        for i in np.flatnonzero(g.source_frame.diff().between(2*stride,(MAX+1)*stride)):
            yield 'gap',g.iloc[i-1],g.iloc[i]
        largest = spans.loc[g.piece.unique()].idxmax()
        p = g[g.piece==largest]
        length = (n%MAX)+1
        if len(p)>=length+10:
            i = (len(p)-length)//2
            yield 'hidden',p.iloc[i-1],p.iloc[i+length]
            n += 1


def cases():
    rows = []
    n = 0
    for c in clips():
        t = read(c)
        by_frame = dict(tuple(t.groupby('source_frame')))
        for sample,p,q in events(t):
            possible = by_frame[q.source_frame]
            small = p.class_name=='motorcycle'
            others = possible[possible.track_id.ne(q.track_id) &
                              possible.class_name.eq('motorcycle').eq(small)]
            variants = [('actual',q)]
            if len(others):
                d = np.hypot(others.x-q.x,others.y-q.y)
                variants.append(('swapped',others.loc[d.idxmin()]))
            for name,v in variants:
                rows.append(dict(clip=c.name,case=n,sample=sample,trial=name,track_id=p.track_id,
                          first=p.source_frame,last=q.source_frame,vehicle=family(p.class_name),
                          missing=(q.source_frame-p.source_frame)//stride-1,
                          x0=p.x,y0=p.y,x1=v.x,y1=v.y,next_id=v.track_id))
            n += 1
    table = pd.DataFrame(rows)
    print(table.groupby(['sample','trial']).missing.agg(['size','sum']),flush=True)
    return table


def follow(frames,x,y,small):
    r = 9 if small else 14
    start = flow_points(frames[0],x,y,r,r)
    active = start.copy()
    mask = np.ones(len(start),bool)
    for i,(a,b) in enumerate(zip(frames,frames[1:]),1):
        if mask.any():
            active[mask],valid = continue_flow(a,b,active[mask])
            mask[mask] = valid
        if i%stride==0:
            dx,dy,count = displacement(start,active,mask)
            yield dx,dy,count


def optical(todo,folder=gaps_trial):
    # Crop each endpoint separately. A wrong successor cannot move the
    # before-camera or expose the hidden centre to either direction.
    active = defaultdict(list)
    for i,q in todo.iterrows():
        for f in range(int(q['first']),int(q['last'])+1):
            active[f].append(i)
    fixed = {f:c.matrix(f) for c in clips() for f in c.frames}
    history,records,registered = {},[],[]
    for f,raw,mat,n,err in register(active):
        registered.append((f,n,err))
        grey = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
        matrix = fixed.get(f,S@T@mat)
        for i in active[f]:
            q = todo.loc[i]
            r = min(320,int(60+32*(1+q.missing)))
            for side,x,y in [('a',q.x0,q.y0),('b',q.x1,q.y1)]:
                # Share the forward flow images of the real and swapped tests.
                key = (q['case'],side,x,y)
                if key not in history:
                    history[key] = {}
                seq = history[key]
                if f not in seq:
                    seq[f] = cv2.warpPerspective(grey,window(x-r,y-r)@matrix,(2*r+1,2*r+1))
            if f!=q['last']:
                continue
            left = history[(q['case'],'a',q.x0,q.y0)]
            right = history[(q['case'],'b',q.x1,q.y1)]
            small = q.vehicle=='motorcycle'
            a = list(follow(list(left.values())[:-1],r,r,small))
            b = list(follow(list(right.values())[:0:-1],r,r,small))
            if len(a)!=q.missing or len(b)!=q.missing:
                raise ValueError('Unexpected source clock')
            for j,((dx,dy,u),(ex,ey,v)) in enumerate(zip(a,reversed(b),strict=True),1):
                records.append((q['case'],q.trial,q['first']+j*stride,
                                q.x0+dx,q.y0+dy,u,q.x1+ex,q.y1+ey,v))
        done = {todo.at[i,'case'] for i in active[f] if f==todo.at[i,'last']}
        history = {key:a for key,a in history.items() if key[0] not in done}
        if len(registered)%250==0:
            print('Raw frames',len(registered),'of',len(active),flush=True)
    pd.DataFrame(registered,columns=['source_frame','inliers','residual']).to_csv(folder/'clock.csv',index=False)
    pd.DataFrame(records,columns='case trial source_frame ax ay na bx by nb'.split()).to_csv(
         folder/'carry.csv',index=False)


def proposals(todo,folder=gaps_trial):
    rows = []
    names = ['person','bicycle','car','motorcycle','bus','truck','van','tricycle']
    for c in clips():
        for q in todo[todo['clip'].eq(c.name)&todo.trial.eq('actual')].itertuples():
            for f in range(q.first+stride,q.last,stride):
                a = c.boxes(f)
                xy = transform(c.matrix(f),(a[:,:2]+a[:,2:4])/2)
                for i,(z,p) in enumerate(zip(a,xy,strict=True)):
                    if int(z[5])<2:
                        continue
                    rows.append([q.case,f,0,i,*p,names[int(z[5])],z[4]])
    pd.DataFrame(rows,columns='case source_frame size index x y name score'.split()).to_csv(
        folder/'cached.csv',index=False)


def resolve(q,options,at,limit=LIMIT):
    data = dict(x=np.nan,y=np.nan,score=np.nan,near=np.nan,error=np.nan,how='',kind='',
                detected=-1,delta=np.hypot(q.ax-q.bx,q.ay-q.by))
    if min(q.na,q.nb)<4:
        return 'missing flow',data
    if data['delta']>limit:
        return 'motion disagreement',data
    p = options[options.name.map(family).eq(q.vehicle)]
    v = p[(np.hypot(p.x-q.ax,p.y-q.ay)<=limit)&(np.hypot(p.x-q.bx,p.y-q.by)<=limit)]
    if v.empty:
        return 'no detector',data
    pick = v.loc[v.score.idxmax()]
    other = at[at.track_id.ne(q.track_id)]
    near = np.hypot(other.x-pick.x,other.y-pick.y).min() if len(other) else np.inf
    data.update(x=pick.x,y=pick.y,score=pick.score,near=near,kind=pick['name'],
                detected=int(pick['index']),how='cache' if pick['size']==0 else str(int(pick['size'])))
    if q.sample=='hidden':
        truth = at[at.track_id.eq(q.track_id)].iloc[0]
        data['error'] = np.hypot(pick.x-truth.x,pick.y-truth.y)
    if near<=2*limit:
        return 'near another ID',data
    if (np.hypot(v.x-pick.x,v.y-pick.y)>limit).any():
        return 'conflict',data
    if pick.score<.35:
        return 'weak',data
    return 'measured',data


def score(todo,extra=False,folder=gaps_trial,limit=LIMIT,tracks=read):
    by_frame = {f:g for c in clips() for f,g in tracks(c).groupby('source_frame')}
    raw = pd.read_csv(folder/'cached.csv')
    if extra:
        raw = pd.concat([raw,pd.read_csv(folder/'proposals.csv')],ignore_index=True)
    crops = dict(tuple(raw.groupby(['case','source_frame'])))
    carry = pd.read_csv(folder/'carry.csv').merge(todo,on=['case','trial'],validate='many_to_one')
    rows = []
    for q in carry.itertuples():
        p = crops.get((q.case,q.source_frame),raw.iloc[:0])
        state,data = resolve(q,p,by_frame[q.source_frame],limit)
        rows.append(dict(case=q.case,trial=q.trial,source_frame=q.source_frame,state=state,**data))
    a = pd.DataFrame(rows).merge(carry,on=['case','trial','source_frame'],validate='one_to_one')
    # Two new points may not compete for one position. Artificial gaps are
    # separate tests and never compete with real ones or with each other.
    cand = a[a['sample'].eq('gap') & a.trial.eq('actual') & a.state.eq('measured')]
    for _,g in cand.groupby('source_frame'):
        if len(g)>1:
            d = g[['x','y']].to_numpy()
            conflict = (np.linalg.norm(d[:,None]-d[None,:],axis=2)<=2*limit).sum(1)>1
            a.loc[g.index[conflict],'state'] = 'collision'
    a['pass'] = a.state.eq('measured')
    a['whole'] = a.groupby(['case','trial'])['pass'].transform('all')
    name = 'retile' if extra else 'cache'
    if limit!=LIMIT:
        name += f'-{limit}'
    a.to_csv(folder/f'{name}-decisions.csv',index=False)
    print(pd.crosstab(a.state,[a['sample'],a.trial]))
    print('Complete gaps',a.drop_duplicates(['case','trial']).groupby(['sample','trial']).whole.sum())
    print('Displacement',a[a['pass']].groupby(['sample','trial']).error.agg(['count','median','max']))
    print(a[a['pass']&a.trial.eq('swapped')][['clip','track_id','next_id','source_frame','error','near']].head(12))
    return a


def run_continuity_gaps():
    cv2.setNumThreads(2)
    gaps_trial.mkdir(exist_ok=True)
    f = gaps_trial/'cases.csv'
    if not f.exists():
        cases().to_csv(f,index=False)
    todo = pd.read_csv(f)
    if 'flow' in sys.argv:
        if not (gaps_trial/'cached.csv').exists():
            proposals(todo)
        if not (gaps_trial/'carry.csv').exists():
            optical(todo)
        score(todo)
    if 'retile' in sys.argv:
        if not (gaps_trial/'proposals.csv').exists():
            detect(gaps_trial,matrices={f:mat for c in clips() for f,mat in c.mats.items()})
        score(todo,True)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "continuity_source": run_continuity_source,
        "continuity_boxes": run_continuity_boxes,
        "continuity_score": run_continuity_score,
        "continuity_gaps": run_continuity_gaps,
    })
