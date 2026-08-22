"""Export observed journeys, geographic references, and queue alternatives on one clock."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from approach_modes import faces
from approach_paths import intervals
from approach_views import REPLAY, TO_EN, cal, transform
from network_body import apply_direct, body_estimates, combine, marks
from network_build import DEST, primary, read, stride, write
from network_events import approaches,band_passages,road_times,screenlines
from network_groups import (annotate,checked_groups,compare,eligibility,section_times,visible)
from network_links import A, B, BASE, arms
from network_sections import (attach_sections,geometry,height_control,lateral_events,
                              transfer_controls)
from road_flow import feature
from road_metrics import medoid, subsection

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
    from network_groups import OFFLINE_CLEARANCE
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


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dry",action="store_true")
    p.add_argument("--legacy",dest="causal",action="store_true",help="Previous retrospective rules, not a causal replay")
    p.add_argument("--offline-checks",type=Path,help="Fresh queue_evidence.py CSV for the primary clip")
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
