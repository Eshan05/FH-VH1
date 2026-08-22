"""Longer visual restart trial, kept separate from the short association pass."""
import sys
from collections import defaultdict

from continuity_source import out,pd,np,cv2,clips,stride,primary
from continuity_links import PPM,exclusive
from continuity_pixels import witness,patches
from continuity_gaps import read
from continuity_score import check, report, qualified, movements, control
from continuity_boxes import assign_pieces

trial = out/'long'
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
            target = trial/f'{"test" if split else "natural"}-{clip.name}.csv'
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
    pd.DataFrame(counts).to_csv(trial/'counts.csv',index=False)
    for kind in ['natural','test']:
        v = pd.concat([pd.read_csv(name) for name in sorted(trial.glob(kind+'-*.csv'))],ignore_index=True)
        v['eligible'] = v.clear & v.hits.ge(3)
        v['selected'] = False
        if kind=='natural':
            for _,g in v[v.eligible].groupby('clip'):
                v.loc[exclusive(g).index,'selected'] = True
        v.to_csv(trial/(kind+'.csv'),index=False)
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


def analyze(directory=trial):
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


if __name__=='__main__':
    trial.mkdir(exist_ok=True)
    if 'collect' in sys.argv:
        collect()
    if 'score' in sys.argv:
        analyze()
