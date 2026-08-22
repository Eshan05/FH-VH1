"""Separate measured motion, expected travel, and support for an approach."""
import numpy as np
import pandas as pd

from network_links import A, B, FPS, PPM, stride, sustained, width_prior
from road_metrics import velocity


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
