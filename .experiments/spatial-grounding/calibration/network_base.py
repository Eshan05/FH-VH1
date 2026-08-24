"""Network base. See README.md for study names."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import pandas as pd
import cv2
from approach_routes import width_prior, changes, DWELL, intervals
from approach_rules import EDGE, faces, sample
from approach_views import FPS, PPM, REPLAY, S, WINDOWS, transform, TO_EN, base, cal, lanes
from continuity_base import assign_pieces, out, primary, stride
from continuity_render import mapped
from junction_geometry import A, cross_sections, layout, qualified, without_window, dest as junction
from junction_evidence import observed, passages
from register import nodes, pair, side, tree
from road_metrics import velocity, distance, station
from approach_transfer import road
from east_routes import INBOUND

# --- network_links ---
# Offline extension of continuity/result. The old observations and clocks are immutable.


BASE = out / "result"
DEST = junction.parent / "network-pass"
B = "north"  # Legacy camera-side key. Never use as a compass heading.
KEY = ["track_id", "source_frame"]


def inputs():
    return {int(p.stem.split("-")[-1]): pd.read_csv(p, low_memory=False)
            for p in sorted(BASE.glob("input-*.csv"))}


def recover(t, supplement):
    """Only transfer a reviewed, isolated detection with both original neighbours."""
    restored = []
    for r in supplement[supplement.source.eq("redetected")].itertuples():
        if not r.score >= .35:
            continue
        frame = t[t.source_frame.eq(r.source_frame)]
        if frame.empty or np.hypot(frame.x-r.x, frame.y-r.y).min() <= 24:
            continue
        anchors = []
        for f in (r.source_frame-stride, r.source_frame+stride):
            ref = supplement[(supplement.path_id == r.path_id) & (supplement.source_frame == f)]
            if len(ref) != 1 or ref.iloc[0].source != "original":
                break
            point = ref.iloc[0]
            q = t[t.source_frame.eq(f)]
            near = q[np.hypot(q.x-point.x, q.y-point.y) <= 1]
            if len(near) != 1:
                break
            anchors.append(near.iloc[0])
        if len(anchors) != 2:
            continue
        a, b = anchors
        if a.track_id != b.track_id or a.class_name != b.class_name:
            continue
        if frame.track_id.eq(a.track_id).any():
            continue
        if np.hypot(r.x-(a.x+b.x)/2,r.y-(a.y+b.y)/2)>.5*PPM:
            continue
        restored.append(dict(clip=a["clip"], track_id=a.track_id, source_frame=r.source_frame,
                             class_name=a.class_name, x=r.x, y=r.y, source="detector",
                             stage="junction supplement", confidence=r.score))
    if not restored:
        return t.copy()
    extra = pd.DataFrame(restored)
    for r in extra.itertuples():
        other = extra[extra.source_frame.eq(r.source_frame) & extra.track_id.ne(r.track_id)]
        if np.hypot(other.x-r.x, other.y-r.y).le(24).any():
            raise ValueError("Overlapping supplement candidates")
    return assign_pieces(pd.concat([t, extra], ignore_index=True))


def fold(t):
    lo, hi = t.source_frame.min()/FPS, t.source_frame.max()/FPS
    overlap = [i for i,(a,b) in enumerate(WINDOWS) if lo < b and hi > a]
    if len(overlap) > 1:
        raise ValueError("Multiple survey folds in clip")
    return overlap[0] if overlap else None


@dataclass
class Arm:
    name: str
    osm_way: str
    axis: np.ndarray
    half: float
    sign: int

    def local(self, t):
        along = self.sign * (t.y-self.axis[0,1])
        s = self.axis[:,1] * self.sign
        offset = t.x - np.interp(t.y*self.sign, s, self.axis[:,0])
        return along, offset


@lru_cache(maxsize=1)
def topology():
    """Find traversable transverse roads attached to the two fitted one-way roads."""
    ways = {w.get("id"):w for w in tree.findall("way")}
    main = {key for _,key,_ in pair}
    common = {n.get("ref") for key in main for n in ways[key].findall("nd")}
    ref = layout()[A]
    mid = (ref["near"]+ref["rim"])/2
    w = width_prior()
    # At the opposite rim use the surveyed main-road edges, not the
    # coordinates of any traveller whose movement we are about to score.
    rim = max(q["rim"] for q in layout().values() if q["axis"] == 0)
    candidates = {A:[], B:[]}
    for key,way in ways.items():
        tags = {n.get("k"):n.get("v") for n in way.findall("tag")}
        if key in main or tags.get("highway") not in {
                "residential", "tertiary", "secondary", "unclassified", "primary"}:
            continue
        seq = [n.get("ref") for n in way.findall("nd")]
        for i,node in enumerate(seq):
            if node not in common:
                continue
            for segment in (seq[i:],seq[:i+1][::-1]):
                if len(segment)<2 or segment[1] in common:
                    continue
                p = transform(S,[nodes[n] for n in segment])
                if abs(p[0,0]-mid)>4*w:
                    continue
                sign = int(np.sign(p[1,1]-p[0,1]))
                if not sign or abs(p[1,0]-p[0,0])>abs(p[1,1]-p[0,1]):
                    continue
                name = A if sign<0 else B
                start = ref["lo"] if name==A else rim+EDGE*w
                y = start+sign*np.arange(0,3*w,1.)
                stop = np.flatnonzero(sign*np.diff(p[:,1])<=0)
                if len(stop):
                    p = p[:stop[0]+1]
                if sign*(p[-1,1]-y[-1])<0 or sign*(y[0]-p[0,1])<0:
                    continue
                x = np.interp(sign*y,sign*p[:,1],p[:,0])
                candidates[name].append((key,np.column_stack([x,y])))
    if any(len(z)!=1 for z in candidates.values()) or candidates[A][0][0]!=side[1]:
        raise ValueError("No unique side roads at the registered junction")
    return {name:values[0] for name,values in candidates.items()}


def sustained(t, inside, along, across, span, monotone=False):
    """Continuous, predominantly longitudinal runs only. No inference across holes."""
    g = t[inside]
    changes = g.piece.ne(g.piece.shift()) | g.source_frame.diff().ne(stride)
    for _, block in g.groupby(changes.cumsum()):
        if len(block)<4:
            continue
        ds = np.diff(along.loc[block.index].values)
        dt = np.diff(across.loc[block.index].values)
        distance = ds.sum()
        if (abs(distance)<span or abs(dt.sum())>.7*abs(distance)
                or np.abs(ds).sum()>1.25*abs(distance)):
            continue
        if monotone and np.any(ds*np.sign(distance)<=0):
            continue
        yield block, "out" if distance>0 else "in"


def branch_offsets(tables):
    """One vote per sustained passage, excluding the main clip from all calibration."""
    w = width_prior()
    leg = Arm(B,*topology()[B],w,1)
    votes = []
    for clip,t in tables.items():
        if clip==primary:
            continue
        s,r = leg.local(t)
        inside = s.between(0,3*w) & r.abs().le(w)
        for g,way in sustained(t,inside,s,r,1.5*w,True):
            if s.loc[g.index].min() <= .5*w:
                votes.append(dict(clip=clip,piece=g.piece.iloc[0],offset=r.loc[g.index].median(),
                                  way=way,first=g.source_frame.iloc[0],last=g.source_frame.iloc[-1]))
    return pd.DataFrame(votes)


def arms(t, votes, correction=True):
    i = fold(t)
    aperture = layout()[A] if i is None else without_window(i)
    left, right = aperture["near"],aperture["rim"]
    road, axis = topology()[A]
    a = axis.copy()
    a[:,0] += (left+right)/2 - a[0,0]
    yield Arm(A,road,a,(right-left)/2,-1)
    other = votes[votes["clip"]!=t["clip"].iloc[0]].groupby("clip").offset.median()
    if len(other)<2 or other.max()-other.min()>width_prior()*.5:
        return
    road, axis = topology()[B]
    b = axis.copy()
    if correction:
        b[:,0] += other.median()
    yield Arm(B,road,b,.5*width_prior(),1)


def assign_branches(k, roads):
    k["road"] = k.link.where(k.state.eq("corridor"),"")
    k["road_basis"] = np.where(k.road.ne(""),"main","")
    k["flow"] = k.travel.where(k.road.ne(""),"")
    k["way"] = k.osm_way.where(k.road.ne(""))
    runs = []
    for arm in roads:
        s,r = arm.local(k)
        hit = s.between(0,arm.sign*(arm.axis[-1,1]-arm.axis[0,1])) & r.abs().lt(arm.half)
        hit &= k.link.eq("")
        for g,way in sustained(k,hit,s,r,.6*width_prior()):
            if k.loc[g.index,"road"].ne("").any():
                raise ValueError("Ambiguous branch")
            k.loc[g.index,["road","road_basis","flow","way"]] = [
                arm.name,"side motion",way,int(arm.osm_way)]
            runs.append(dict(piece=int(g.piece.iloc[0]),link=arm.name,end=way,
                             first=int(g.source_frame.iloc[0]),last=int(g.source_frame.iloc[-1]),
                             near=float(s.loc[g.index].min())))
    return runs


def observed_turns(k, runs):
    """Keep original gates. A separate B screen needs an observed second gate."""
    clip = int(k["clip"].iloc[0])
    sections = cross_sections(k, mode="motion", omit_window=fold(k))
    routes = list(passages(k,sections,clip))
    stable = qualified(sections.assign(lateral="inside"),stride)
    k["gate"] = ""
    k["gate_flow"] = ""
    for (piece,link,end),q in stable.groupby(["piece","link","end"]):
        frames = {f for r in q.itertuples() for f in range(r.first,r.last+1,stride)}
        ix = k.index[(k.piece==piece)&k.source_frame.isin(frames)]
        k.loc[ix,["gate","gate_flow"]] = [link,end]
    for b in runs:
        if b["link"]!=B or b["near"]>.5*width_prior():
            continue
        q = stable[stable.piece.eq(b["piece"])]
        if b["end"]=="out":
            q = q[q["last"]<b["first"]].sort_values("last")
            if q.empty or q.iloc[-1].end!="in":
                continue
            a = q.iloc[-1]
            begin,end,origin,dest = a["last"],b["first"],a.link,B
        else:
            q = q[q["first"]>b["last"]].sort_values("first")
            if q.empty or q.iloc[0].end!="out":
                continue
            a = q.iloc[0]
            begin,end,origin,dest = b["last"],a["first"],B,a.link
        if any(p.piece==b["piece"] and p.path.source_frame.min()<=end
               and p.path.source_frame.max()>=begin for p in routes):
            continue
        routes.append(observed(k,stride,clip,b["piece"],begin,end,origin,dest))
    return routes


def bind(t, votes, reference, correction=True):
    k = mapped(t,reference)
    roads = list(arms(k,votes,correction))
    runs = assign_branches(k,roads)
    routes = observed_turns(k,runs)
    k["route"] = ""
    info = []
    for p in routes:
        first,last = int(p.path.source_frame.iloc[0]),int(p.path.source_frame.iloc[-1])
        ix = p.path.index
        if k.loc[ix,"route"].ne("").any():
            raise ValueError("Two movements at the same sample")
        k.loc[ix,"route"] = p.name
        g = k[k.piece==p.piece]
        sides = []
        for name,sign,f in ((p.origin,-1,first),(p.destination,1,last)):
            a = g[(g.road==name)&((g.source_frame-f)*sign>=0)&
                  g.flow.eq("in" if sign<0 else "out")]
            sides.append(len(a))
        # Gate qualification needs observations before/after the emitted line.
        evidence = g[g.source_frame.between(first-3*stride,last+3*stride)]
        info.append(dict(clip=int(p.clip),track_id=p.track,piece=p.piece,origin=p.origin,
                         destination=p.destination,first=first,last=last,samples=len(ix),
                         entry_samples=sides[0],exit_samples=sides[1],
                         redetected=int(evidence.stage.eq("junction supplement").sum()),
                         crop_samples=int(g.stage.eq("arm crop").sum())))
    return k,pd.DataFrame(info),roads


def run_network_links():
    tables = inputs()
    votes = branch_offsets(tables)
    print(votes)
    ref = pd.read_csv(REPLAY)
    for patch,correct in [(False,False),(False,True),(True,True)]:
        t = tables[primary]
        if patch:
            t = recover(t,pd.read_csv(junction/"supplement.csv"))
        k,info,roads = bind(t,votes,ref,correct)
        print("supplement, offset",patch,correct,len(k),len(info))
        print(k.groupby(["road","flow"]).size().to_dict())
        print(info.groupby(["origin","destination"]).size())
        print(info[(info.redetected>0)|(info.origin==B)|(info.destination==B)])
        print((info.entry_samples.gt(0).astype(int)+info.exit_samples.gt(0)).value_counts())


# --- network_motion ---
# Separate measured motion, expected travel, and support for an approach.


def signed(delta, across, variation, intervals):
    clear = (intervals>=3) & (np.abs(delta)>PPM) & (np.abs(delta)>.7*np.abs(across))
    clear &= variation <= 1.25*np.abs(delta)
    return np.select([clear & (delta>0), clear & (delta<0)], [1,-1], 0)


def observed_motion(k):
    """A clipped +/-0.6 s window; no copying a bearing from the map or across a gap."""
    if not k.index.equals(pd.RangeIndex(len(k))):
        raise ValueError("Motion expects contiguous indices")
    i = np.arange(len(k))
    piece = k.groupby("piece",sort=False)
    if not piece.source_frame.diff().dropna().eq(stride).all():
        raise ValueError("Hole in piece")
    radius = max(1, round(.6*FPS/stride))
    left = np.maximum(i-radius, i-piece.cumcount().values)
    right = np.minimum(i+radius, i+piece.cumcount(ascending=False).values)
    n = right-left
    xy = k[["x","y"]].to_numpy()
    travel = np.vstack(([0.,0.],np.cumsum(np.abs(np.diff(xy,axis=0)),axis=0)))

    def sign(a,b,vertical=False):
        axis = int(vertical)
        return signed(xy[b,axis]-xy[a,axis],xy[b,1-axis]-xy[a,1-axis],
                      travel[b,axis]-travel[a,axis],b-a)

    du,dv = (xy[right]-xy[left]).T
    en = k[["east","north"]].to_numpy()
    de,dn = (en[right]-en[left]).T
    distance = np.hypot(du,dv)
    mobile = (distance>PPM)&(n>=3)
    low = (n*stride/FPS>=1) & (distance<=PPM) & (np.linalg.norm(travel[right]-travel[left],axis=1)<2*PPM)
    k["heading_deg"] = np.where(mobile,np.degrees(np.arctan2(de,dn))%360,np.nan)
    k["motion_basis"] = np.select([n<3, n==2*radius, i-left<radius],
                                  ["short","centred","start"],"end")
    k["motion_state"] = np.select([mobile,low],["moving","low motion"],"uncertain")
    sx,sy = sign(left,right),sign(left,right,True)
    # Avoid converting a lateral turn into a longitudinal sign when measuring a leg.
    k["axis_motion"] = np.select([sx>0,sx<0],["E","W"],"")
    k["cross_motion"] = sy
    # Mask either half of the temporal support on known, centred moving samples.
    sample = (n==2*radius)&(sx!=0)&k.link.ne("").values
    checks = []
    for side,est in [("past only",sign(left,i)),("future only",sign(i,right))]:
        used = sample & (est!=0)
        checks.append(dict(side=side,available=int(sample.sum()),signed=int(used.sum()),
                           disagree=int((used&(est!=sx)).sum())))
    speed,k["speed_basis"] = velocity(k,stride)
    k["speed_kmh"] = np.linalg.norm(speed,axis=1)*3.6
    return checks


def attach(k, reference):
    """Layered assignments. The broad prior remains secondary, never a surveyed leg."""
    meta = reference[reference.link.notna()].drop_duplicates("link").set_index("link")
    k["edge_road"] = ""
    for link in k.near_link[k.near_link.ne("")].unique():
        sign = 1 if meta.loc[link,"direction"]=="E" else -1
        hit = (k.near_link.eq(link)|k.road.eq(link)) & ~k.state.eq("direction conflict")
        for g,way in sustained(k,hit,k.x*sign,k.y,.5*width_prior()):
            if way!="out":
                continue
            eligible = g.road.eq("") & g.near_link.eq(link) & g.axis_motion.eq(meta.loc[link,"direction"])
            k.loc[g.index[eligible],"edge_road"] = link

    k["map_link"] = k.road
    k["support"] = k.road_basis
    k["map_flow"] = k.flow
    valid = k.state.ne("direction conflict")
    for col,label in (("edge_road","moving prior"),("gate","gate only"),("route","connector")):
        hit = valid & k.map_link.eq("") & k[col].ne("")
        k.loc[hit,"map_link"] = k.loc[hit,col]
        k.loc[hit,"support"] = label
        if col=="gate":
            k.loc[hit,"map_flow"] = k.loc[hit,"gate_flow"]
        elif col=="edge_road":
            k.loc[hit,"map_flow"] = k.loc[hit,col].map(meta.travel)
            k.loc[hit,"way"] = k.loc[hit,col].map(meta.osm_way).astype("Int64")
    k["map_approach"] = k.map_link.map(meta.approach).fillna("")
    arm = k.map_link.isin([A,B])
    k.loc[arm,"map_approach"] = k.loc[arm,"map_link"]
    expected = k.map_link.map(meta.direction).fillna("")
    sign = k.axis_motion
    k["observed_flow"] = ""
    on_main = expected.ne("") & sign.ne("")
    k.loc[on_main,"observed_flow"] = k.loc[on_main,"map_flow"]
    wrong = on_main & sign.ne(expected)
    k.loc[wrong,"observed_flow"] = k.loc[wrong,"map_flow"].map({"in":"out","out":"in"})
    on_arm = k.cross_motion*k.map_link.map({A:-1,B:1}).fillna(0)
    k.loc[on_arm>0,"observed_flow"] = "out"
    k.loc[on_arm<0,"observed_flow"] = "in"
    contrary = k.observed_flow.ne("") & k.map_flow.ne("") & k.observed_flow.ne(k.map_flow)
    conflict = ~valid | contrary
    k.loc[conflict,["map_link","map_flow","map_approach"]] = ""
    k.loc[conflict,"support"] = "conflict"
    k.loc[conflict,"way"] = pd.NA
    k.loc[k.support.eq(""),"support"] = "unassigned"
    k["observed_motion"] = k.axis_motion
    k.loc[arm,"observed_motion"] = k.loc[arm,"observed_flow"]
    k.loc[k.motion_state.ne("moving"),"observed_motion"] = k.loc[
        k.motion_state.ne("moving"),"motion_state"]
    k.loc[k.observed_motion.eq(""),"observed_motion"] = "off axis"


def leg_support(k, info):
    """Use the same unbroken piece for every tier, never a different occurrence of the ID."""
    for row in info.itertuples():
        g = k[k.piece.eq(row.piece)]
        for role,link,sign,f in (("entry",row.origin,-1,row.first),("exit",row.destination,1,row.last)):
            q = g[g.map_link.eq(link)&g.map_flow.eq("in" if sign<0 else "out")&
                  ((g.source_frame-f)*sign>=0)]
            samples = q.support.isin(["main","side motion"])
            tier = "road" if samples.any() else "prior" if q.support.eq("moving prior").any() else "gate"
            info.loc[row.Index,role+"_samples"] = int(samples.sum())
            info.loc[row.Index,role+"_support"] = tier
    return info


def attach_motion(k, info, reference):
    controls = observed_motion(k)
    attach(k,reference)
    leg_support(k,info)
    return pd.DataFrame(controls)


# --- network_sections ---
# Directed, finite measurement axes. A road side is never described as a lane.


LEVEL = {"paint":"paint", "paint end":"cap", "streams":"stream", "geometry":"side"}


@dataclass(frozen=True)
class Section:
    link: str
    basis: str
    part: int
    side: str
    ring: np.ndarray
    axis: np.ndarray
    width: float

    @property
    def key(self):
        return f"{self.link}/{LEVEL[self.basis]}{self.part}/{self.side}"

    @property
    def length(self):
        return float(distance(self.axis)[-1])


def section(link,basis,part,side,a,b,line=None):
    axis = (a+b)/2 if line is None else line
    x = transform(S,axis)[:,0]
    if (x[-1]>x[0])!=link.endswith("-E"):
        axis = axis[::-1]
    if (np.diff(distance(axis))<=0).any():
        raise ValueError("Repeated station")
    width = float(np.median(np.linalg.norm(a-b,axis=1)))
    return Section(link,basis,int(part),side,np.vstack([a,b[::-1],a[:1]]),axis,width)


def bands(modes=None):
    for side,a,b in lanes():
        yield section(INBOUND,"paint",1,side,a,b)
    cap = pd.read_csv(base/"cap.csv")
    for (link,part),p in cap.groupby(["link","part"]):
        p = p.sort_values("x")
        for side,l,r in (("median","near","split"),("outer","split","rim")):
            a,b = (transform(TO_EN,p[["x",key]].values) for key in (l,r))
            yield section(link,"paint end",part,side,a,b)
    if modes is None:
        modes = pd.read_csv(base/"modes.csv").set_index("link")
    for link,part,p in faces():
        if link==INBOUND:
            continue
        mode = modes.loc[link]
        split = mode.split if mode.supported else .5
        def line(u):
            return transform(TO_EN,np.column_stack((p.x,p.median_y+u*(p.edge_y-p.median_y))))
        for name,lo,hi,peak in (("median",0.,split,mode.low),("outer",split,1.,mode.high)):
            basis = "streams" if mode.supported else "geometry"
            axis = line(peak if mode.supported else .5*(lo+hi))
            yield section(link,basis,part,name,line(lo),line(hi),axis)


@lru_cache(maxsize=1)
def geometry():
    return {b.key:b for b in bands()}


def attach_sections(k):
    k["band"] = ""
    k["envelope"] = ""
    k["station_m"] = np.nan
    k["inset_m"] = np.nan
    xy = k[["east","north"]].to_numpy()
    for key,b in geometry().items():
        valid = k.link.eq(b.link)&k.basis.eq(b.basis)&k.map_part.eq(b.part)
        picked = valid & k.support.eq("main") & k["where"].eq(b.side)
        mask = b.ring.astype("float32")
        inside = np.array([cv2.pointPolygonTest(mask,tuple(pos),True) for pos in xy[valid]])
        idx = k.index[valid][inside>=-1.e-4]
        if not k.index[picked].isin(idx).all() or k.loc[picked,"band"].ne("").any():
            raise ValueError(f"Inconsistent assignment: {key}")
        # Keep unlabelled border observations as possible intervening blockers.
        k.loc[picked,"band"] = key
        k.loc[idx,"envelope"] = key
        k.loc[idx,"station_m"] = station(xy[idx],b.axis)
        k.loc[idx,"inset_m"] = inside[inside>=-1.e-4]
    if not k.band.ne("").equals(k.support.eq("main") & k["where"].ne("")):
        raise ValueError("Missing band")
    k["lane"] = k["where"].where(k.band.ne("") & k.basis.isin(["paint","paint end"]),"")
    k["stream"] = k["where"].where(k.band.ne("") & k.basis.eq("streams"),"")
    k["road_side"] = k["where"].where(k.band.ne("") & k.basis.eq("geometry"),"")


def lateral_events(k):
    q = k[k.support.eq("main")].copy()
    q["path_id"] = q.piece
    events = changes(q,stride)
    if not len(events):
        return pd.DataFrame(columns="track_id piece link basis status".split())
    events["interpretation"] = events.basis.map(
        {"paint":"stripe","paint end":"end stripe","streams":"stream split","geometry":"road half"})
    return events


def ray_shift(points, height):
    """Sensitivity only. The model camera origin is not a GNSS contact point."""
    foot = np.array(cal["east_north_yaw"][:2])
    return foot + (points-foot)*(1-height/cal["effective_height_m"])


def height_control(k,height):
    # Repeat the full guarded lateral decision, including shoulder, cap and
    # obstruction checks; a displaced centre still inside its polygon can fail.
    idx = k.index[k.band.ne("")]
    a = k.loc[idx,["track_id","source_frame","class_name"]].copy()
    xy = ray_shift(k.loc[idx,["east","north"]].values,height)
    a[["x","y"]] = transform(S,xy)
    a["link"] = ""
    for link,_,p in faces():
        hit = sample(a,p).between(0,1)
        if a.loc[hit,"link"].ne("").any():
            raise ValueError("Overlapping faces")
        a.loc[hit,"link"] = link
    z = road(a,INBOUND)
    h = k.loc[idx]
    if not np.array_equal(z[["track_id","source_frame"]].values,h[["track_id","source_frame"]].values):
        raise ValueError("Order changed")
    result = np.full(len(k),"",dtype=object)
    result[idx] = np.select([z.link.values!=h.link.values,
                             (z.basis.fillna("").values!=h.basis.values)|(z.map_part.values!=h.map_part.values),
                             z["where"].fillna("").eq("").values,z["where"].values!=h["where"].values],
                            ["off link","other section","withheld","opposite"],"same")
    return result


def transfer_controls():
    d = pd.read_csv(base/"transfer/checks.csv")
    d = d[d["set"].eq("support") & d.mark.isin(["m","o"])]
    # The unmarked alternatives were defined only off the painted carriageway.
    out = []
    for link,g in d.groupby("expected_link"):
        for option in (["side"] if link==INBOUND else ["geometric","occupancy","side"]):
            counts = g[option+"_result"].value_counts()
            out.append(dict(link=link,option=option,picks=len(g),agree=counts.get("agree",0),
                         missing=counts.get("missing",0),withheld=counts.get("withheld",0),
                         other=len(g)-counts.reindex(["agree","withheld","missing"],fill_value=0).sum()))
    return pd.DataFrame(out)


# --- network_events ---
# Observed transition brackets. No invented crossing frame or lateral label at a gate.


def approaches(k, info):
    records = []
    index = {i:g for i,g in k.groupby("piece")}
    for r in info.itertuples(index=False):
        g = index[r.piece]
        row = dict(r._asdict(),start=int(g.source_frame.iloc[0]),end=int(g.source_frame.iloc[-1]))
        for label,road,sign,f in [("in",r.origin,-1,r.first),("out",r.destination,1,r.last)]:
            line = g[g.map_link.eq(road)&g.map_flow.eq(label)&g.band.ne("")&
                     ((g.source_frame-f)*sign>=0)]
            stable = [a for a in intervals(line,stride,["band"]) if (len(a)-1)*stride/FPS>=DWELL]
            row[label+"_band"] = ""
            row[label+"_age_s"] = np.nan
            if stable:
                hit=stable[-1].iloc[-1] if sign<0 else stable[0].iloc[0]
                row[label+"_band"]=hit.band
                row[label+"_age_s"]=abs(hit.source_frame-f)/FPS
        records.append(row)
    return pd.DataFrame(records)


def screenlines(k):
    # Two ends of every finite survey. Record a gap bracket separately;
    # it is not a measured passage or a new link between the two pieces.
    a,b = k.iloc[:-1],k.iloc[1:].reset_index(drop=True)
    delta = b.source_frame-a.source_frame
    rows = []
    for link,part,face in faces():
        east = link.endswith("-E")
        sign = 1 if east else -1
        for label,p in (("start",face.iloc[0 if east else -1]),("end",face.iloc[-1 if east else 0])):
            lo,hi=sorted([p.median_y,p.edge_y])
            ok = (b.track_id.eq(a.track_id) & (sign*(a.x-p.x)<=0)&(sign*(b.x-p.x)>=0)&
                  (sign*(b.x-a.x)>0)&a.y.between(lo,hi)&b.y.between(lo,hi))
            forward = a.axis_motion.eq(link[-1])&b.axis_motion.eq(link[-1])
            gap = delta.between(2*stride,4*stride)&forward
            pairs = a[ok & (delta.eq(stride)|gap)]
            for i in pairs.drop_duplicates("track_id").index:
                rows.append(dict(link=link,part=part,screen=label,track_id=int(a.at[i,"track_id"]),
                            before=int(a.at[i,"source_frame"]),after=int(b.at[i,"source_frame"]),
                            missing=int(delta[i]//stride-1),status="adjacent" if delta[i]==stride else "interval"))
    return pd.DataFrame(rows)


def band_passages(k):
    """One downstream traversal of a band midpoint per unbroken piece per band."""
    z = k[k.band.ne("")].copy()
    mid = z.band.map({name:.5*s.length for name,s in geometry().items()})
    along = z.station_m-mid
    continuous = z.band.eq(z.band.shift()) & z.piece.eq(z.piece.shift()) & z.source_frame.diff().eq(stride)
    hit = continuous & along.shift().le(0)&along.gt(0)&z.axis_motion.eq(z.link.str[-1])
    q = z.loc[hit,["track_id","piece","source_frame","band"]].drop_duplicates(["piece","band"])
    q["previous_frame"] = q.source_frame-stride
    return q


def road_times(k,arms):
    keys = [(name,"in" if name in ("NW-E","SE-W") else "out") for name,_,_ in faces()]
    keys.extend((a.name,f) for a in arms for f in ("in","out"))
    z=k[k.support.isin(["main","side motion"])].copy()
    z["signed"] = z.observed_flow.ne("")
    z["low"] = z.motion_state.eq("low motion")
    z["lateral"] = z.band.ne("")
    q = z.groupby(["source_frame","map_link","map_flow"]).agg(
        centres=("track_id","size"),speed_n=("speed_kmh","count"),median_kmh=("speed_kmh","median"),
        signed=("signed","sum"),low_motion=("low","sum"),lateral=("lateral","sum"))
    idx = pd.MultiIndex.from_tuples([(f,*key) for f in sorted(k.source_frame.unique())
                                     for key in sorted(set(keys))],names=q.index.names)
    q = q.reindex(idx)
    for col in ("centres","speed_n","signed","low_motion","lateral"):
        q[col] = q[col].fillna(0).astype(int)
    return q.reset_index()


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "network_links": run_network_links,
    })
