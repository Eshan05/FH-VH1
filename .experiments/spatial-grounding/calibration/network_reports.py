"""Network reports. See README.md for study names."""

from collections import defaultdict
from types import SimpleNamespace
import cv2
import numpy as np
import pandas as pd
import argparse
import json
from approach_routes import continue_flow, displacement, intervals
from approach_views import H, W, PPM, FPS, images, transform, REPLAY, TO_EN, cal
from continuity_base import clips, stride
from junction_evidence import FOUR_WHEELS, collapse
from junction_geometry import flow_points, layout
from network_evidence import BASE, DEST, primary, read, write
from network_queues import annotate, eligibility, groups, checked_groups, compare, section_times, visible
from network_base import attach_sections, geometry, approaches, band_passages, road_times, screenlines, A, B, arms, height_control, lateral_events, transfer_controls, width_prior
from road_base import PPM as TO_TILE
from road_studies import box_sizes, image_edges, consensus, feature
from road_metrics import SLOW_KMH, medoid, subsection, distance
from pathlib import Path
from approach_rules import faces

# --- network_body ---
# Direct raw-frame checks for changed memberships, without extrapolating group extents.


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
    from network_queues import visible, OFFLINE_CLEARANCE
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


def run_network_body():
    main()


# --- network_export ---
# Export observed journeys, geographic references, and queue alternatives on one clock.


# Names A and B are display labels. Internal 'south' and 'north' are legacy keys.
ALIASES = {A:"Side A",B:"Side B"}
SAMPLE = ("source_frame time_s track_id piece control_piece source stage class_name motor_family "
          "majority_fraction old_body body x y lon lat east north map_link map_approach map_flow "
          "support way route observed_motion observed_flow motion_basis heading_deg speed_kmh "
          "speed_basis band lane stream road_side station_m inset_m same_1m same_2m stable_height "
          "mobile slow queue").split()


def public(s):
    return ALIASES.get(s,s)


def put(path,clip,features):
    data=dict(type="FeatureCollection",name=path.stem,clip=int(clip),calibration=cal,
              aliases=ALIASES,attribution="Map fit: OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright",
              features=list(features))
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,allow_nan=False,separators=(",",":"))


def trace(g,role,**fields):
    if g.piece.nunique()!=1 or not g.source_frame.diff().dropna().eq(stride).all():
        raise ValueError("Geographic line would connect separate pieces")
    f = feature(role,"LineString",g[["east","north"]].values,
                track_id=int(g.track_id.iloc[0]),piece=int(g.piece.iloc[0]),
                first=int(g.source_frame.iloc[0]),last=int(g.source_frame.iloc[-1]),
                stride=int(stride),samples=len(g),**fields)
    if len(g)==1:
        geom=f["geometry"]
        geom.update(type="Point",coordinates=geom["coordinates"][0])
    return f


def map_geometry(roads,reference):
    meta=reference[reference.link.notna()].drop_duplicates("link").set_index("link")
    for name,part,p in faces():
        a,b = [transform(TO_EN,p[["x",col]].values) for col in ("median_y","edge_y")]
        ring = np.vstack([a,b[::-1],a[:1]])
        yield feature("main road","Polygon",ring,link=name,part=int(part),
                      osm_way=int(meta.loc[name,"osm_way"]),travel=meta.loc[name,"travel"])
    for a in roads:
        yield feature("side reference","LineString",transform(TO_EN,a.axis),link=a.name,
                      label=public(a.name),osm_way=int(a.osm_way),direction="out",half_px=float(a.half))
    for name,b in geometry().items():
        tags=dict(band=name,link=b.link,part=b.part,basis=b.basis,side=b.side,length_m=b.length)
        yield feature("band","Polygon",b.ring,**tags)
        yield feature("axis","LineString",b.axis,**tags)


def segments(k):
    for g in intervals(k,stride,["map_link","support","map_flow","band","route"]):
        r=g.iloc[0]
        yield trace(g,"assignment",link=r.map_link,approach=r.map_approach,flow=r.map_flow,
                    band=r.band,support=r.support,route=r.route,
                    osm_way=int(r.way) if pd.notna(r.way) else None)


def journeys(k,info):
    events,full,grouped=[],[],[]
    for (a,b),g in info.groupby(["origin","destination"],sort=True):
        paths=[]
        for v in g.itertuples():
            part=k[k.piece.eq(v.piece)]
            p=part[part.source_frame.between(v.first,v.last)]
            if len(p)!=v.samples or not p.route.eq(a+" > "+b).all():
                raise ValueError("Lost passage")
            tag=dict(origin=a,destination=b,
                     entry_support=v.entry_support,exit_support=v.exit_support,
                     in_band=v.in_band,out_band=v.out_band,original=bool(v.original_crossing))
            events.append(trace(p,"crossing",**tag))
            full.append(trace(part,"individual journey",gate_in=int(v.first),gate_out=int(v.last),**tag))
            paths.append(p)
        chosen=medoid([p[["east","north"]].values for p in paths])
        grouped.append(trace(paths[chosen],"desire line",origin=a,destination=b,
                      crossings=len(paths),singleton=len(paths)==1,
                      track_ids=[int(i) for i in g.track_id],
                      both_roads=int((g.entry_support.eq("road") & g.exit_support.eq("road")).sum())))
    return events,full,grouped


def queue_shapes(q,label):
    for r in q.itertuples():
        axis=geometry()[r.band].axis
        base=dict(layer=label,source_frame=int(r.source_frame),band=r.band,
                  ids=[int(i) for i in r.ids.split()],body_status=r.body_status,
                  near_start=bool(r.near_start),near_end=bool(r.near_end))
        yield feature("centre span","LineString",subsection(axis,r.tail_m,r.head_m),
                      span_m=float(r.span_m),**base)
        if pd.notna(r.visible_m):
            yield feature("visible extent","LineString",subsection(axis,r.body_tail_m,r.body_head_m),
                          span_m=float(r.visible_m),**base)


def baseline():
    old=checked_groups().rename(columns={"status":"body_status"})
    df=pd.read_csv(BASE/"map/groups.csv").rename(columns={"model_centre_span_m":"span_m"})
    return df.merge(old[["source_frame","lane","ids","band","body_status","visible_m",
                         "body_tail_m","body_head_m"]],on=["source_frame","lane","ids"],
                    how="left",validate="1:1")


def measure(k,clip,folder,*,offline_checks=None,causal=False):
    from network_queues import OFFLINE_CLEARANCE
    if causal and offline_checks is not None:
        raise ValueError("Offline evidence cannot be used for causal queues")
    attach_sections(k)
    for h in (1,2):
        k[f"same_{h}m"]=height_control(k,h)
    offline = not causal
    eligibility(k,retrospective=offline)
    q,comparisons=compare(k,clearance=OFFLINE_CLEARANCE if offline else None)
    annotate(k,q)
    if len(q):
        q=visible(q,clip)
        if offline and clip==primary:
            if offline_checks is None:
                offline_checks=pd.read_csv(folder/"guarded-checks.csv")
            q=body_estimates(combine(q,offline_checks),k,offline_checks)
        elif causal and (folder/"direct-checks.csv").exists():
            q=combine(q,pd.read_csv(folder/"direct-checks.csv"))
    else:
        for col in ("visible_m","body_head_m","body_tail_m"):
            q[col]=np.nan
        q["body_status"]=""
    times=section_times(k,q)
    passings=band_passages(k)
    flow=passings.groupby(["source_frame","band"]).size().rename("midpoint_passes")
    times=times.join(flow,on=["source_frame","band"])
    times["midpoint_passes"]=times.midpoint_passes.fillna(0).astype(int)
    return q,times,comparisons,passings


def publish(folder,clip,dst,save=True,*,offline_checks=None,causal=False):
    src=folder/str(clip)
    k,info=read(src)
    roads=list(arms(k,pd.read_csv(folder/"branch-offsets.csv")))
    if clip==primary and not causal and offline_checks is None:
        offline_checks=pd.read_csv(src/"guarded-checks.csv")
    q,times,comparisons,passings=measure(k,clip,src,offline_checks=offline_checks,causal=causal)
    info=approaches(k,info)
    events,full,flows=journeys(k,info)
    changes=lateral_events(k)
    parts=screenlines(k)
    road=road_times(k,roads)
    layers={"network":list(map_geometry(roads,pd.read_csv(REPLAY))),
            "traces":[trace(g,"track piece") for _,g in k.groupby("piece")],
            "assignments":list(segments(k)),"journeys":full,"crossings":events,
            "desire-lines":flows,"queues":list(queue_shapes(q,"mixed"))}
    tables={"samples.csv.gz":k[SAMPLE],"movements.csv":info,"bands.csv":times,
            "roads.csv":road,"screenlines.csv":parts,"band-passes.csv":passings,
            "queues.csv":q,"lateral.csv":changes,"queue-trials.csv":comparisons}
    if clip==primary:
        previous=baseline()
        tables["body-comparison.csv"]=previous
        layers["body-comparison"]=list(queue_shapes(previous,"large-vehicle control"))
        data=pd.read_csv(src/"direct-checks.csv") if causal else offline_checks
        tables["endpoint-checks.csv"]=marks(data)
        tables["direct-control.csv"]=apply_direct(previous,data)
        tables["lateral-controls.csv"]=transfer_controls()
        labels=pd.read_csv(BASE.parent/"entry-audit"/"passages.csv")
        gate=parts[(parts.link=="NW-E")&(parts.screen=="start")]
        tables["entry-checks.csv"]=labels[["track_id","review_frame","entry"]].merge(
            gate,on="track_id",how="outer",validate="1:1")
    print(clip,"contacts",k.band.ne("").sum(),"changes",len(changes),"screenlines",len(parts),
          "queues",len(q),q.visible_m.notna().sum(),"with ends;",
          "layers",{i:len(j) for i,j in layers.items()},flush=True)
    if not save:
        for items in layers.values():
            json.dumps(items,allow_nan=False)
        return tables,layers
    if dst.exists():
        raise FileExistsError(dst)
    dst.mkdir(parents=True)
    for name,table in tables.items():
        write(table,dst/name)
    for name,items in layers.items():
        put(dst/f"{name}.geojson",clip,items)


def run_network_export():
    p=argparse.ArgumentParser()
    p.add_argument("--dry",action="store_true")
    p.add_argument("--legacy",dest="causal",action="store_true",help="Previous retrospective rules, not a causal replay")
    p.add_argument("--offline-checks",type=Path,help="Fresh queue_runs.py queue_evidence CSV for the primary clip")
    p.add_argument("--base",type=Path,default=DEST)
    p.add_argument("clips",nargs="*",type=int)
    a=p.parse_args()
    ids=a.clips or [primary,*sorted(int(f.name) for f in a.base.iterdir()
                                    if f.name.isdigit() and f.name!=str(primary))]
    if a.offline_checks and ids!=[primary]:
        p.error("Offline evidence is for the primary clip only; specify its clip number")
    for clip in ids:
        checks=pd.read_csv(a.offline_checks) if a.offline_checks else None
        dst=a.base/str(clip)/("map-legacy" if a.causal else "map-offline" if checks is not None else "map")
        publish(a.base,clip,dst,not a.dry,offline_checks=checks,causal=a.causal)


# --- network_partial ---
# Real one-ended positions in the junction, not inferred turns or queue members.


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


def run_network_partial():
    p=argparse.ArgumentParser()
    p.add_argument("--dry",action="store_true")
    build(DEST,not p.parse_args().dry)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "network_body": run_network_body,
        "network_export": run_network_export,
        "network_partial": run_network_partial,
    })
