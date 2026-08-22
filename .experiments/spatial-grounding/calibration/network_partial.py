"""Real one-ended positions in the junction, not inferred turns or queue members."""
import argparse

import cv2
import numpy as np
import pandas as pd

from junction_gates import layout
from network_build import DEST, read, write
from network_export import put, trace
from network_links import A,B,arms,stride,width_prior
from road_metrics import distance


def envelope(roads):
    sides = {a.name:a for a in roads}
    points=[]
    for name,s in layout().items():
        if name==A:
            a=sides[name]
            points.extend([[a.axis[0,0]+x,s["hi"]] for x in (-a.half,a.half)])
        else:
            points.extend([[s["hi"]*s["sign"],s[key]] for key in ("near","rim")])
    if B in sides:
        a=sides[B]
        points.extend([[a.axis[0,0]+x,a.axis[0,1]] for x in (-a.half,a.half)])
    return cv2.convexHull(np.float32(points))


def prefix(g,poly):
    """Read away from the only qualifying gate, into the intersection."""
    gates = g.gate.ne("") | (g.road.eq(B)&g.road_basis.eq("side motion"))
    witnesses = g[gates]
    if not len(witnesses):
        return None
    which = witnesses.gate.replace("",B)
    flow = witnesses.gate_flow.where(witnesses.gate.ne(""),witnesses.flow)
    if which.nunique()!=1 or flow.nunique()!=1:
        return None
    link,direction = which.iloc[0],flow.iloc[0]
    step = 1 if direction=="in" else -1
    r = witnesses.iloc[-1 if step>0 else 0]
    if r.support=="conflict":
        return None
    s = layout()[link] if link!=B else dict(sign=-1,axis=1)
    inside=[]
    prev=r.source_frame
    for p in g[(g.source_frame-r.source_frame)*step>0].iloc[::step].itertuples():
        if (p.source_frame-prev!=stride*step or p.support!="unassigned" or
                cv2.pointPolygonTest(poly,(p.x,p.y),False)<0):
            break
        delta = (p.x-r.x,p.y-r.y)
        advance = delta[s["axis"]]*s["sign"]
        if advance<0:
            break
        inside.append((p.Index,advance,abs(delta[1-s["axis"]])))
        prev=p.source_frame
    if len(inside)<3:
        return None
    reached=next((v for v in inside if v[1]>=.25*width_prior()),None)
    if reached is None or reached[2]>1.5*reached[1]:
        return None
    return link,direction,int(r.source_frame),sorted(v[0] for v in inside)


def censor(g,row,poly):
    """Keep half a journey by distance. The route label must not enter the search."""
    a=g[g.source_frame.between(row.first,row.last)]
    d=distance(a[["x","y"]].to_numpy())
    mid=a.source_frame.iloc[np.searchsorted(d,.5*d[-1])]
    for sign,truth,role in ((1,row.origin,"in"),(-1,row.destination,"out")):
        part=g[(g.source_frame-mid)*sign<=0].copy()
        mask=part.support.eq("connector")
        part.loc[mask,"support"]="unassigned"
        part.loc[mask,"map_link"]=""
        part["route"]=""
        result=prefix(part,poly)
        yield dict(track_id=row.track_id,piece=row.piece,role=role,target=truth,
                   predicted=result[0] if result else "",direction=result[1] if result else "",
                   count=len(result[3]) if result else 0)


def study(k,events,roads):
    poly=envelope(roads)
    partial,checks,features=[],[],[]
    paths={i:g for i,g in k.groupby("piece")}
    records=set(events.piece)
    eligible=k.loc[k.gate.ne("")|k.road.eq(B),"piece"].unique()
    for i in eligible:
        if i in records:
            continue
        g=paths[i]
        a=prefix(g,poly)
        if a is None:
            continue
        name,role,f,idx=a
        h=k.loc[idx]
        if h.support.ne("unassigned").any() or h.route.ne("").any():
            raise ValueError("Only unresolved samples can be context")
        p=dict(track_id=int(g.track_id.iloc[0]),piece=int(i),leg=name,flow=role,gate=f,
               first=int(h.source_frame.iloc[0]),last=int(h.source_frame.iloc[-1]),samples=len(h))
        partial.append(p)
        features.append(trace(h,"junction context",known_leg=name,flow=role,gate=f))
    for r in events.itertuples():
        checks.extend(censor(paths[r.piece],r,poly))
    return pd.DataFrame(partial,columns="track_id piece leg flow gate first last samples".split()),pd.DataFrame(checks),features


def context_keys(folder):
    d=pd.read_csv(folder/"partial.csv")
    return {(f,r.track_id):(r.leg,r.flow) for r in d.itertuples()
            for f in range(r.first,r.last+1,stride)}


def build(folder,save):
    votes=pd.read_csv(folder/"branch-offsets.csv")
    for d in sorted(folder.glob("[0-9]*/map")):
        k,j=read(d.parent)
        q,v,features=study(k,j,list(arms(k,votes)))
        named=v.predicted.ne("")
        errors=named&((v.target!=v.predicted)|(v.direction!=v.role))
        print(d.parent.name,len(q),q.samples.sum(),"context;",
              named.sum(),"/",len(v),"censored;",errors.sum(),"conflicts",flush=True)
        if save:
            write(q,d/"partial.csv")
            write(v,d/"censor-checks.csv")
            put(d/"partial.geojson",int(d.parent.name),features)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dry",action="store_true")
    build(DEST,not p.parse_args().dry)
