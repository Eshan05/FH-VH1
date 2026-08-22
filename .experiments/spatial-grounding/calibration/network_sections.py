"""Directed, finite measurement axes. A road side is never described as a lane."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd

from approach_modes import faces, sample
from approach_paths import changes
from approach_transfer import road
from approach_views import S, TO_EN, base, cal, lanes, transform
from east_approach import INBOUND
from network_links import stride
from road_metrics import distance, station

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
