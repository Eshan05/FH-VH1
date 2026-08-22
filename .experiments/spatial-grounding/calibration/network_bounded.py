"""Queue centres from a forward-only feed. No replayed rider joins or body caches."""
from collections import deque, defaultdict
from types import SimpleNamespace
from time import perf_counter
import cv2
import numpy as np
import pandas as pd
from network_groups import aligned, family, FPS, stride, DWELL_S, SLOW_KMH
from network_sections import bands, station, TO_EN, transform
from network_groups import MIN_GAP, MAX_GAP, OFFLINE_CLEARANCE
from pathlib import Path


def staggered(obs):
    """No bridging across fast cars, central blockers or long gaps."""
    keep=[]
    for i,p in enumerate(obs):
        if i and i+1<len(obs) and p.bike and not p.slow:
            a,b=obs[i-1],obs[i+1]
            if a.slow and b.slow and a.body and b.body and MIN_GAP<=b.station_m-a.station_m<=MAX_GAP:
                u,v=b.east-a.east,b.north-a.north
                if abs(u*(p.north-a.north)-v*(p.east-a.east))>OFFLINE_CLEARANCE*np.hypot(u,v):
                    continue
        keep.append(p)
    return keep

N = int(np.ceil(FPS*DWELL_S/stride))


class QueueStream:
    def __init__(self, seconds,policy="staggered"):
        if seconds not in (0,1,2):
            raise ValueError(seconds)
        self.lag = int(seconds*FPS//stride)
        self.pending = deque()
        self.tracks = {}
        self.policy=policy
        modes=pd.read_csv(Path(__file__).with_name("queue_modes.csv")).set_index("link")
        self.lanes = [(b,np.float32(b.ring)) for b in bands(modes)]
        self.last = None

    def push(self,f,raw,matrix):
        if self.last is not None and f-self.last!=stride:
            raise ValueError("Missing sample; start a fresh stream")
        self.last=f
        current={}
        items=[]
        xy=transform(TO_EN@matrix,raw[["x","y"]].to_numpy()) if len(raw) else []
        for r,(x,y) in zip(raw.itertuples(),xy,strict=True):
            kind=family(r.class_name)
            if kind not in ("large","tricycle","motorcycle"):
                continue
            for b,polygon in self.lanes:
                if cv2.pointPolygonTest(polygon,(float(x),float(y)),False)<0:
                    continue
                s=station(np.array([[x,y]]),b.axis)[0]
                key=(r.track_id,b.key)
                track=self.tracks.get(key)
                if track is None:
                    track=SimpleNamespace(history=deque(maxlen=N+1),lo=s,hi=s)
                current[key]=track
                track.lo=min(track.lo,s)
                track.hi=max(track.hi,s)
                h=track.history
                p=SimpleNamespace(track_id=r.track_id,station_m=s,east=x,north=y,
                                  body=kind=="large",band=b.key,track=track,width=b.width,
                                  slow=False,confirmed=False,bike=kind=="motorcycle")
                h.append(p)
                # Only pending observations need access to the live mobility range.
                if len(h)==N+1:
                    p.travel=(s-h[0].station_m)*3.6*FPS/(N*stride)
                    p.slow=np.hypot(x-h[0].east,y-h[0].north)*3.6*FPS<=SLOW_KMH*N*stride
                    if all(t.slow for t in h):
                        for t in h:
                            t.confirmed=True
                items.append(p)
                break
        for key in self.tracks.keys()-current.keys():
            self.tracks[key].history.clear()
        self.tracks=current
        self.pending.append((f,items))
        if len(self.pending)>self.lag:
            return self.emit()

    def prepare(self,f,order):
        return order

    def emit(self):
        f,items=self.pending.popleft()
        buckets=defaultdict(list)
        for p in items:
            # Snapshot without mutating the history used for later dwell decisions.
            buckets[p.band].append(SimpleNamespace(**{**vars(p),"slow":
                p.confirmed and p.track.hi-p.track.lo>p.width}))
        rows=[]
        for band,obs in buckets.items():
            order=self.prepare(f,sorted(obs,key=lambda p:p.station_m))
            if self.policy!="original":
                order=staggered(order)
            for chain in aligned(order,True,stagger=self.policy=="staggered"):
                q=[p for row in chain for p in row]
                if q[-1].station_m-q[0].station_m>=3:
                    rows.append((f,self.last,band,q[0].station_m,q[-1].station_m,
                                 " ".join(str(p.track_id) for p in q)))
        return f,rows


def replay(feed,seconds,policy="staggered"):
    stream=QueueStream(seconds,policy)
    results={}
    ms=[]
    for f,raw,matrix in feed:
        start=perf_counter()
        out=stream.push(f,raw,matrix)
        if out is not None:
            results[out[0]]=out[1]
        ms.append(1000*(perf_counter()-start))
    while stream.pending:
        f,rows=stream.emit()
        results[f]=rows
    return results,np.array(ms)


def inputs(clip):
    t=pd.read_csv(clip.folder/"tracks.csv")
    parts=dict(tuple(t[t["clip"]==clip.name].groupby("source_frame")))
    return [(f,parts[f],clip.matrix(f)) for f in clip.frames]


def table(results):
    return pd.DataFrame([row for rows in results.values() for row in rows],
        columns="source_frame available_frame band tail_m head_m ids".split())


if __name__=="__main__":
    import argparse
    from continuity_source import clips
    parser=argparse.ArgumentParser()
    parser.add_argument("--lag",type=int,default=1,choices=[0,1,2],
                        help="Maximum lookahead in seconds, rounded down to whole samples")
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    result,_=replay(inputs(next(clips("main"))),args.lag)
    table(result).to_csv(args.out,index=False,mode="x")
