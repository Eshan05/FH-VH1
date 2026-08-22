"""Observed transition brackets. No invented crossing frame or lateral label at a gate."""
import numpy as np
import pandas as pd

from approach_modes import faces
from approach_paths import DWELL, intervals
from network_links import FPS,stride
from network_sections import geometry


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
