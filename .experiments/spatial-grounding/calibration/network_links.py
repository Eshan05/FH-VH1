"""Offline extension of continuity/result. The old observations and clocks are immutable."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from approach_edges import width_prior
from approach_modes import EDGE
from approach_views import FPS, PPM, REPLAY, S, WINDOWS, transform
from continuity_boxes import assign_pieces
from continuity_map import mapped
from continuity_source import out, primary, stride
from junction_gates import A, cross_sections, layout, qualified, without_window
from junction_routes import observed, passages
from junction_views import dest as junction
from register import nodes, pair, side, tree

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


if __name__=="__main__":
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
