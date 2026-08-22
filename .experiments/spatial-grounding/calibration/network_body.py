"""Direct raw-frame checks for changed memberships, without extrapolating group extents."""
from collections import defaultdict
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from approach_verify import continue_flow, displacement
from approach_views import H, W, PPM, FPS, images, transform
from continuity_source import clips, stride
from junction_boxes import FOUR_WHEELS, collapse
from junction_motion import flow_points
from network_build import BASE, DEST, primary, read, write
from network_groups import annotate, eligibility, groups
from network_sections import attach_sections, geometry
from road_ends_view import PPM as TO_TILE
from road_envelope import box_sizes, image_edges, consensus
from road_metrics import SLOW_KMH

KEY = ["source_frame","track_id"]
STEPS = int(np.ceil(FPS/stride))
BODY_FILE = DEST/str(primary)/"direct-checks.csv"


def boxes(clip, members):
    rows = []
    classes = {"large":FOUR_WHEELS,"motorcycle":{3},"tricycle":{7}}
    for f,g in members.groupby("source_frame"):
        raw,_ = collapse(clip.boxes(f))
        d = raw[raw[:,4]>=.35]
        xy = transform(clip.matrix(f),(d[:,:2]+d[:,2:4])/2)
        for r in g.itertuples():
            dist = np.linalg.norm(xy-[r.x,r.y],axis=1)
            hits = np.flatnonzero((dist<=8)&np.isin(d[:,5],list(classes[r.motor_family])))
            if len(hits)!=1:
                continue
            j = hits[0]
            if np.count_nonzero(np.hypot(g.x-xy[j,0],g.y-xy[j,1])<=8)!=1:
                continue
            rows.append([f,r.track_id,*d[j,:5],dist[j]])
    return pd.DataFrame(rows,columns=KEY+["x1","y1","x2","y2","score","box_error_px"])


def evidence(k, clip):
    # Also measure original members regardless of the mixed filter outcome.
    old = pd.read_csv(BASE/"bodies"/"members.csv")
    idx = pd.MultiIndex.from_frame(k[KEY])
    members = k[k.queue | idx.isin(pd.MultiIndex.from_frame(old[KEY]))].copy()
    members["lane"] = members.band
    view = SimpleNamespace(lanes={i:b.axis for i,b in geometry().items()},mats=clip.mats)
    hits = members.merge(boxes(clip,members),on=KEY,validate="1:1")
    sizes = box_sizes(view,hits)
    q = hits.merge(sizes,on=KEY+["piece"],validate="1:1")
    by_frame = {f:g for f,g in q.groupby("source_frame")}
    requests = defaultdict(set)
    for r in members.itertuples():
        for i in range(STEPS):
            f = r.source_frame-i*stride
            if f in clip.mats and f-stride in clip.mats:
                requests[f].add(r.piece)
    times = set(requests)|{f-stride for f in requests}
    starts = {f:g.set_index("piece") for f,g in k[k.source_frame.isin(times)].groupby("source_frame")}
    steps, ends = {},[]
    prev = None
    for f,raw in images(sorted(times)):
        if f in by_frame:
            for r in by_frame[f].itertuples():
                ends.append([f,r.track_id,r.score,r.box_error_px,r.chord,*image_edges(view,raw,r)])
        gray = cv2.cvtColor(cv2.warpPerspective(raw,clip.matrix(f),(W,H)),cv2.COLOR_BGR2GRAY)
        if f in requests:
            if prev!=f-stride:
                raise ValueError("Missing camera step")
            for piece in requests[f]:
                if piece not in starts[prev].index or piece not in starts[f].index:
                    continue
                p = starts[prev].loc[piece]
                r = starts[f].loc[piece]
                rx,ry = (21,10) if p.body else (10,8)
                pts = flow_points(before,p.x,p.y,rx,ry)
                v,mask = continue_flow(before,gray,pts)
                dx,dy,n = displacement(pts,v,mask)
                if n>=4 and np.hypot(r.x-p.x-dx,r.y-p.y-dy)<=6:
                    steps[f,piece]=[dx,dy]
        prev,before=f,gray
    edges = pd.DataFrame(ends,columns=KEY+"score box_error_px chord rear front".split())
    for side in ("rear","front"):
        edges[side+"_m"]=[consensus(c,v) for c,v in zip(edges.chord,edges[side],strict=True)]
    speeds = []
    for r in members.itertuples():
        motions = [steps.get((r.source_frame-j*stride,r.piece)) for j in range(STEPS)]
        good = [v for v in motions if v is not None]
        speed = np.nan
        if len(good)==STEPS:
            speed = np.linalg.norm(np.sum(good,axis=0))*3.6*FPS/(STEPS*stride*PPM)
        speeds.append([r.source_frame,r.track_id,r.motor_family,len(good),speed])
    result = pd.DataFrame(speeds,columns=KEY+["family","steps","flow_kmh"])
    known = old.loc[old.support.eq("conflict"),KEY]
    result["past_conflict"]=pd.MultiIndex.from_frame(result[KEY]).isin(pd.MultiIndex.from_frame(known))
    return result.merge(edges,on=KEY,how="left",validate="1:1")


def apply_direct(q,checks):
    checks = checks.set_index(KEY)
    rows = []
    for g in q.itertuples():
        ids = [int(t) for t in g.ids.split()]
        p = checks.loc[[(g.source_frame,t) for t in ids]]
        rear,front = p.rear_m.iloc[0],p.front_m.iloc[-1]
        start,end = g.tail_m-rear,g.head_m+front
        status = "direct"
        if p.past_conflict.any() or p.flow_kmh.gt(SLOW_KMH).any():
            status = "speed conflict"
        elif p.flow_kmh.isna().any():
            status = "motion missing"
        elif not np.isfinite(start+end):
            status = "unconfirmed end"
        elif start<0 or end>geometry()[g.band].length:
            status = "beyond survey"
        if status!="direct":
            start=end=np.nan
        rows.append([status,start,end,end-start])
    result = q.copy()
    result[["test","start_m","end_m","direct_m"]] = pd.DataFrame(rows,index=q.index)
    return result


def combine(q,checks):
    """Only supplement unsupported results; keep contradicted evidence in the audit."""
    z = apply_direct(q,checks)
    take = z.body_status.isin(["centres only","unconfirmed end","motion missing"]) & z.test.eq("direct")
    z.loc[take,["body_tail_m","body_head_m","visible_m"]] = z.loc[
        take,["start_m","end_m","direct_m"]].to_numpy()
    z.loc[take,"body_status"]="direct"
    z["motion_dispute"] = z.test.eq("speed conflict")|z.body_status.eq("speed conflict")
    z.loc[z.motion_dispute,["body_tail_m","body_head_m","visible_m"]] = np.nan
    return z.drop(columns=["start_m","end_m"])


def bracket_edges(samples, side):
    """Interpolate body offsets, never positions, between agreeing nearby views."""
    field = side+"_m"
    values = samples[field]
    times = samples.source_frame.where(values.notna())
    # A missing sample or a band/piece change breaks the run.
    cut = (samples.piece.ne(samples.piece.shift()) | samples.band.ne(samples.band.shift())
           | samples.source_frame.diff().ne(stride)).cumsum()
    left,right = values.groupby(cut).ffill(),values.groupby(cut).bfill()
    before = samples.source_frame-times.groupby(cut).ffill()
    after = times.groupby(cut).bfill()-samples.source_frame
    good = (before.le(FPS/2) & after.le(FPS/2) & values.isna()
            & (left-right).abs().le(.15*np.minimum(left,right)))
    return values.where(~good,left+(right-left)*before/(before+after).replace(0,np.nan))


def body_estimates(q,k,checks):
    """Geometric extent only. Never upgrade a motion dispute or a missing flow check."""
    obs = k.loc[k.queue,KEY+["piece","band"]].merge(checks,on=KEY,validate="1:1",how="left")
    obs = obs.sort_values(["piece","source_frame"])
    for side in ("rear","front"):
        obs[side+"_estimate"] = bracket_edges(obs,side)
    lookup = obs.set_index(KEY)
    rows = []
    for g in q.itertuples():
        ids = list(map(int,g.ids.split()))
        rear = lookup.loc[(g.source_frame,ids[0])]
        front = lookup.loc[(g.source_frame,ids[-1])]
        lo,hi = g.tail_m-rear.rear_estimate,g.head_m+front.front_estimate
        if not np.isfinite(lo+hi):
            status = "missing edge"
        elif lo<0 or hi>geometry()[g.band].length:
            status = "beyond survey"
        else:
            status = "direct" if np.isfinite(rear.rear_m+front.front_m) else "bracketed"
            rows.append([lo,hi,hi-lo,status])
            continue
        rows.append([np.nan,np.nan,np.nan,status])
    out = q.copy()
    out[["estimated_tail_m","estimated_head_m","estimated_m","edge_basis"]] = pd.DataFrame(rows,index=q.index)
    return out


def marks(d):
    picked=pd.read_csv(BASE/"bodies"/"audit.csv")
    q = picked.merge(d,on=KEY,validate="m:1")
    q["new_px"]=np.where(q.side.eq("front"),q.front_m,q.rear_m)*TO_TILE
    return q[KEY+["side","mark_px","paired_px","new_px"]]


def main():
    import argparse
    from network_groups import visible, OFFLINE_CLEARANCE
    parser=argparse.ArgumentParser()
    parser.add_argument("--legacy",action="store_true")
    causal=parser.parse_args().legacy
    path=BODY_FILE if causal else BODY_FILE.with_name("guarded-checks.csv")
    cv2.setNumThreads(2)
    k,_=read(DEST/str(primary))
    attach_sections(k)
    # No sensitivity label enters the image test.
    k["same_1m"]=k["same_2m"]=""
    eligibility(k,retrospective=not causal)
    q=groups(k,clearance=None if causal else OFFLINE_CLEARANCE)
    annotate(k,q)
    if path.exists():
        checks = pd.read_csv(path)
    else:
        checks = evidence(k,next(clips("main")))
        write(checks,path)
    diag = apply_direct(visible(q,primary),checks)
    print(pd.crosstab(diag.body_status,diag.test))
    both = diag.dropna(subset=["visible_m","direct_m"])
    print("Shared lengths",len(both),(both.visible_m-both.direct_m).abs().quantile([.5,.9,1.]).to_dict())
    p=marks(checks).dropna(subset=["mark_px","new_px"])
    print("Visual marks",len(p),(p.new_px-p.mark_px).abs().quantile([.5,.9,1.]).to_dict())
    result=combine(visible(q,primary),checks)
    print(result.body_status.value_counts(),result.visible_m.notna().sum())


if __name__=="__main__":
    main()
