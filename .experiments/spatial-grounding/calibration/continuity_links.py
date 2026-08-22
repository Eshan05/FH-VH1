"""Offline candidate generator. Only sampled positions and their clock enter."""
from dataclasses import dataclass
import numpy as np

from approach_views import PPM
from east_replay import stride

MAX_SKIP = 12


@dataclass
class Path:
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
        yield Path(int(tag),g.class_name.eq('motorcycle').all(),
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
