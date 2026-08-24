"""Network queues. See README.md for study names."""

import numpy as np
import pandas as pd
import cv2
from network_evidence import BASE, primary, family
from network_base import FPS, stride, geometry, bands, station, TO_EN, transform
from road_metrics import DWELL_S, MAX_GAP, MIN_GAP, SLOW_KMH
from collections import deque, defaultdict
from types import SimpleNamespace
from time import perf_counter
from pathlib import Path

# --- network_groups ---
# Slow groups on actual section arcs. Candidate centres and visible ends stay separate.


OFFLINE_CLEARANCE = 1.25
COLUMNS = ("source_frame band ids vehicles rows small_members abreast tail_m head_m "
           "span_m near_start near_end height_sensitive").split()


def eligibility(k, *, retrospective=False):
    """A bad frame may not veto a whole ID. Do not pool across a discontinuity."""
    raw = k.class_name.map(family)
    k["motor_family"] = ""
    k["majority_fraction"] = 0.
    for kind in ("large","motorcycle","tricycle"):
        fraction = raw.eq(kind).groupby(k.piece).transform("mean")
        pick = fraction.gt(.5)
        k.loc[pick,"motor_family"] = kind
        k.loc[pick,"majority_fraction"] = fraction[pick]
    k["old_body"] = raw.eq("large").groupby(k.track_id).transform("all")
    k["body"] = k.motor_family.eq("large")
    k["motor"] = k.motor_family.ne("")
    s = k.groupby(["piece","envelope"]).station_m
    progress = s.transform("max")-s.transform("min")
    k["mobile"] = progress.gt(k.envelope.map({key:b.width for key,b in geometry().items()}))
    can = k.mobile & k.band.ne("") & k.speed_kmh.le(SLOW_KMH)
    reset = ~can | k.piece.ne(k.piece.shift()) | k.band.ne(k.band.shift())
    samples = can.groupby(reset.cumsum()).cumsum()
    k["slow"] = can & ((samples-1)*stride/FPS>=DWELL_S) & k.motor
    if retrospective:
        # Offline only: mark the onset after observing a full uninterrupted dwell.
        run = (reset | k.source_frame.diff().ne(stride)).cumsum()
        duration = (can.groupby(run).transform("sum")-1)*stride/FPS
        elapsed = can.groupby(run).cumsum().sub(1)*stride/FPS
        k["slow"] = can & k.motor & duration.ge(DWELL_S) & (
            elapsed.ge(DWELL_S) | slow_approach(k))
    k["stable_height"] = k.same_1m.eq("same")&k.same_2m.eq("same")


def slow_approach(k):
    """A centred speed can look slow while a vehicle is still braking."""
    n = int(np.ceil(DWELL_S*FPS/stride))
    cut = (k.piece.ne(k.piece.shift()) | k.band.ne(k.band.shift())
           | k.source_frame.diff().ne(stride)).cumsum()
    delta = k.groupby(cut)[["east","north"]].diff(n)
    return np.hypot(delta.east,delta.north).le(SLOW_KMH*n*stride/(3.6*FPS))


def abreast(row,p):
    # Do not infer a longer line from side-by-side small vehicles. Reject
    # near-identical positions, pairs of cars and an arbitrarily wide row.
    if p.station_m-row[0].station_m>=MIN_GAP:
        return False
    for v in row:
        along = p.station_m-v.station_m
        d2 = (p.east-v.east)**2+(p.north-v.north)**2
        if (v.body and p.body) or d2-along**2 < .75**2:
            return False
    return True


def aligned(obs,peers,*,stagger=False):
    rows = []
    for p in obs:
        if rows and p.slow:
            gap = p.station_m-rows[-1][-1].station_m
            if MIN_GAP<=gap<=MAX_GAP:
                rows.append([p])
                continue
            if peers and gap<MIN_GAP and abreast(rows[-1],p):
                rows[-1].append(p)
                continue
            if stagger and gap<MIN_GAP and p.bike and rows[-1][-1].body:
                v=rows[-1][-1]
                lateral2=(p.east-v.east)**2+(p.north-v.north)**2-gap**2
                if lateral2>=.75**2 and len(rows[-1])==2 and rows[-1][0].bike:
                    # Two separated riders can flank the same longer vehicle.
                    first=rows[-1][0]
                    if np.hypot(first.east-p.east,first.north-p.north)>=2.0:
                        rows[-1].append(p)
                        continue
        if len(rows)>=2:
            yield rows
        rows = [[p]] if p.slow else []
    if len(rows)>=2:
        yield rows


def beside_line(obs, clearance):
    """Skip only isolated, unassigned two-wheelers outside the line of slow centres."""
    for i,p in enumerate(obs):
        if 0 < i < len(obs)-1 and not p.band and p.motor_family=="motorcycle":
            a,b = obs[i-1],obs[i+1]
            if a.slow and b.slow and MIN_GAP <= b.station_m-a.station_m <= MAX_GAP:
                u,v = b.east-a.east,b.north-a.north
                distance = abs(u*(p.north-a.north)-v*(p.east-a.east))
                if distance > clearance*np.hypot(u,v):
                    continue
        yield p


def groups(k,which="motor",peers=True,*,clearance=None):
    # Unassigned observations inside the envelope are blockers, not members.
    # Even an unknown family blocks a mixed queue spanning its location.
    hit = k.envelope.ne("")
    if which!="motor":
        hit &= k[which]
    rows = []
    fields = ("source_frame envelope track_id east north station_m body slow stable_height").split()
    if clearance is not None:
        if clearance <= 0:
            raise ValueError("Expected positive lateral clearance")
        fields.extend(["band","motor_family"])
    z = k.loc[hit,fields].sort_values(["source_frame","envelope","station_m","track_id"])
    for (f,key),g in z.groupby(["source_frame","envelope"],sort=False):
        if g.slow.sum()<2:
            continue
        observations = g.itertuples()
        if clearance is not None:
            observations = beside_line(list(observations),clearance)
        for chain in aligned(observations,peers):
            q = [p for row in chain for p in row]
            tail,head = q[0].station_m,q[-1].station_m
            if head-tail<3:
                continue
            rows.append([f,key," ".join(str(p.track_id) for p in q),len(q),len(chain),
                         sum(not p.body for p in q),len(q)-len(chain),tail,head,head-tail,
                         tail<MAX_GAP,geometry()[key].length-head<MAX_GAP,
                         sum(not p.stable_height for p in q)])
    return pd.DataFrame(rows,columns=COLUMNS)


def checked_groups():
    """Exact group membership only. No carried-forward, imputed or scaled body ends."""
    q = pd.read_csv(BASE/"bodies"/"checked.csv")
    main = {v.side:key for key,v in geometry().items() if v.basis=="paint"}
    q["band"] = q.lane.map(main)
    return q.rename(columns={"tail_m":"body_tail_m","head_m":"body_head_m",
                             "status":"body_status","supported":"body_supported"})


def visible(q,clip):
    key = ["source_frame","band","ids"]
    data = checked_groups()
    if clip!=primary:
        data = data.iloc[:0]
    ref = data[key+["centre_m","body_tail_m","body_head_m","visible_m","body_status"]]
    result=q.merge(ref,on=key,how="left",validate="1:1")
    match=result.centre_m.notna()
    if not np.allclose(result.loc[match,"centre_m"], result.loc[match,"span_m"],atol=.001):
        raise ValueError("Control stations differ")
    result["body_status"]=result.body_status.fillna("centres only")
    return result.drop(columns="centre_m")


def annotate(k, q):
    index = pd.MultiIndex.from_frame(k[["source_frame","track_id"]])
    k["queue"] = False
    for row in q.itertuples():
        ids = [int(i) for i in row.ids.split()]
        keys = [(row.source_frame, i) for i in ids]
        ix = index.get_indexer(keys)
        if (len(set(ids))!=row.vehicles or (ix<0).any() or k.loc[ix,"queue"].any()
                or not k.loc[ix,"band"].eq(row.band).all() or not k.loc[ix,"slow"].all()):
            raise ValueError("Invalid membership")
        k.loc[ix,"queue"] = True


def section_times(k,q):
    z = k[k.band.ne("")].copy()
    z["trailing"] = z.speed_basis.eq("trailing")
    z["small"] = z.motor & ~z.body
    index = pd.MultiIndex.from_product([sorted(k.source_frame.unique()),list(geometry())],
                                       names=["source_frame","band"])
    p = z.groupby(index.names).agg(centres=("track_id","size"),speed_n=("speed_kmh","count"),
               median_kmh=("speed_kmh","median"),trailing=("trailing","sum"),
               small=("small","sum"),stable_height=("stable_height","sum"),
               slow=("slow","sum"),queued=("queue","sum")).reindex(index)
    g = q.groupby(index.names).agg(groups=("ids","size"),max_span_m=("span_m","max"),
                                   max_visible_m=("visible_m","max"))
    p = p.join(g)
    for col in ("centres","speed_n","trailing","small","stable_height","slow","queued","groups"):
        p[col] = p[col].fillna(0).astype(int)
    return p.reset_index()


def compare(k, *, clearance=None):
    opts = [("whole ID", "old_body",False),("piece majority","body",False),
            ("all single file","motor",False),("mixed","motor",True)]
    trials = []
    for name,kind,peers in opts:
        q=groups(k,kind,peers,clearance=clearance if peers else None)
        for level,g in q.groupby(q.band.map({i:b.basis for i,b in geometry().items()})):
            trials.append(dict(mode=name,level=level,snapshots=len(g),frames=g.source_frame.nunique(),
                 with_small=int(g.small_members.gt(0).sum()),with_peers=int(g.abreast.gt(0).sum()),
                 member_samples=int(g.vehicles.sum()),max_span_m=g.span_m.max()))
    return q,pd.DataFrame(trials)


def run_network_groups():
    from network_evidence import read, DEST
    from network_base import attach_sections, height_control
    k,_=read(DEST/str(primary))
    attach_sections(k)
    for h in (1,2):
        k[f"same_{h}m"]=height_control(k,h)
    eligibility(k)
    q,tests=compare(k)
    mixed=visible(q,primary)
    annotate(k,mixed)
    print(tests.round(1).to_string(index=False))
    print(mixed.groupby(["band","body_status"]).size())
    print(k[k.body & ~k.old_body].groupby("track_id").agg({"source_frame":"size","slow":"sum","queue":"sum"}))
    print(mixed[mixed.small_members>0].nlargest(5,"span_m").round(1).to_string(index=False))


# --- network_bounded ---
# Queue centres from a forward-only feed. No replayed rider joins or body caches.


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


def run_network_bounded():
    import argparse
    from continuity_base import clips
    parser=argparse.ArgumentParser()
    parser.add_argument("--lag",type=int,default=1,choices=[0,1,2],
                        help="Maximum lookahead in seconds, rounded down to whole samples")
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    result,_=replay(inputs(next(clips("main"))),args.lag)
    table(result).to_csv(args.out,index=False,mode="x")


# --- network_waiting ---
# Temporal hypothesis, retaining observed positions only.


class Waiting(QueueStream):
    def __init__(self,seconds,*,identity_only=False):
        super().__init__(seconds)
        self.identity_only=identity_only
        self.active={}
        self.seq=0
        self.events=[]
        self.previous={}

    def prepare(self,f,order):
        for i in ([] if self.identity_only else reversed(range(len(order)))):
            p=order[i]
            if not p.body or p.slow:
                continue
            speed=getattr(p,"travel",None)
            if speed is None or not -1<=speed<=2*SLOW_KMH:
                continue
            old=self.previous.get((p.band,p.track_id))
            if old and f-old[0]<=N*stride and f-old[1]<=N*stride:
                p.slow=True
                continue
            if not i+1<len(order):
                continue
            lead=order[i+1]
            gap=lead.station_m-p.station_m
            if not lead.slow or not MIN_GAP<=gap<=MAX_GAP:
                continue
            mobile=p.track.hi-p.track.lo>p.width
            if mobile and old and old[0]==f-stride and speed<=old[2] and gap<=old[3]:
                p.slow=True
            elif not mobile and p.confirmed and i and order[i-1].slow and (
                    MIN_GAP<=p.station_m-order[i-1].station_m<=MAX_GAP):
                p.slow=True
        for i,p in enumerate(order):
            key=p.band,p.track_id
            old=self.previous.get(key)
            gap=order[i+1].station_m-p.station_m if i+1<len(order) else -1
            self.previous[key]=(f,old[1] if old else -100000,getattr(p,"travel",-100),gap)
        return order

    def emit(self):
        f,rows=super().emit()
        self.previous={k:v for k,v in self.previous.items() if f-v[0]<=N*stride}
        seen=set()
        candidates=[]
        for j,(_,_,band,tail,head,ids) in enumerate(rows):
            members=set(map(int,ids.split()))
            for num,e in self.active.items():
                overlap=len(members&e.members)
                if e.band==band and overlap and f-e.f<=N*stride:
                    candidates.append((overlap/len(members|e.members),j,num))
        match={}
        for _,j,num in sorted(candidates,reverse=True):
            if j not in match and num not in seen:
                match[j]=num
                seen.add(num)
        for j,(_,_,band,tail,head,ids) in enumerate(rows):
            members=set(map(int,ids.split()))
            if j not in match:
                self.seq+=1
                match[j]=self.seq
            num=match[j]
            old=self.active.get(num)
            phase="first seen" if not old else "reacquired" if f-old.f>stride else (
                "head departure" if old.front not in members else "joining" if members-old.members else "holding")
            self.events.append((f,num,phase,band,tail,head,ids))
            self.active[num]=SimpleNamespace(f=f,band=band,members=members,front=int(ids.split()[-1]))
            for tid in members:
                key=band,tid
                at,last,speed,gap=self.previous[key]
                if 0<=speed<=SLOW_KMH:
                    self.previous[key]=(at,f,speed,gap)
        for num,e in list(self.active.items()):
            if f-e.f>N*stride:
                self.events.append((f,num,"lost or cleared",e.band,None,None,""))
                del self.active[num]
        return f,rows


# --- causal_motion ---
# Forward-only box forecasts and a registered queue hypothesis.


class Forecast:
    def __init__(self):
        self.history={}
        self.last=None

    def observe(self,f,boxes):
        if self.last is not None and f<=self.last:
            raise ValueError("Expected increasing timestamps")
        self.last=f
        self.history={i:h for i,h in self.history.items() if f-h[-1][0]<=2*stride}
        for i,box in boxes.items():
            self.history.setdefault(i,deque(maxlen=4)).append((f,box.copy()))

    def predict(self,f):
        if self.last is None or f<self.last:
            raise ValueError("Forecasts must follow observations")
        for i,h in self.history.items():
            last,box=h[-1]
            age=f-last
            if age>2*stride or (age>stride and len(h)<3):
                continue
            v=np.zeros(2)
            if len(h)>1:
                dt=last-h[0][0]
                v=((box-h[0][1]).reshape(2,2).mean(axis=0))/dt
            yield i,box+np.tile(v*age,2),age


class CausalLine(Waiting):
    """Confirm a persistent moving platoon, not just vehicles below a speed cutoff."""
    def __init__(self):
        super().__init__(0,identity_only=True)
        self.pairs={}

    def prepare(self,f,order):
        self.pairs={k:v for k,v in self.pairs.items() if f-v[0]<=stride}
        cars=[p for p in order if p.body]
        links=[]
        for a,b in zip(cars,cars[1:]):
            gap=b.station_m-a.station_m
            key=(a.band,a.track_id,b.track_id)
            previous,count,oldgap=self.pairs.get(key,(-1,0,gap))
            speeds=[getattr(p,"travel",np.inf) for p in (a,b)]
            valid=(MIN_GAP<=gap<=MAX_GAP and min(speeds)>=-1 and
                   max(speeds)<=2*SLOW_KMH and abs(speeds[0]-speeds[1])<=SLOW_KMH)
            count=(count+1 if previous==f-stride and gap<=oldgap+.5 else 1) if valid else 0
            self.pairs[key]=(f,count,gap)
            links.append(count>N)
        for j in range(len(links)-1):
            if links[j] and links[j+1]:
                chain=cars[j:j+3]
                if sum(p.track.hi-p.track.lo>p.width for p in chain)>=2:
                    for p in chain:
                        p.slow=True
        return super().prepare(f,order)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "network_groups": run_network_groups,
        "network_bounded": run_network_bounded,
    })
