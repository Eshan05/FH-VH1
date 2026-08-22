"""Freeze a new evidence table for each local window. No detector call on import."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from network_links import (B,BASE,DEST,KEY,REPLAY,arms,bind,branch_offsets,
                           inputs,junction,primary,recover,stride)
from network_motion import attach_motion
from network_tail import Evidence, extend, extension

EVENT = "clip track_id origin destination first last samples".split()
STRING = ("link direction motion state travel approach near_link road road_basis flow gate gate_flow route "
          "edge_road map_link map_flow map_approach support axis_motion observed_flow where basis measured_lane "
          "side reason observed_motion motion_basis speed_basis motion_state stage source").split()


def write(df, path):
    if df.empty and not len(df.columns):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(path,index=False,mode="x",compression="infer")


def read(dst):
    k = pd.read_csv(dst/"positions.csv.gz",low_memory=False,float_precision="round_trip")
    for col in STRING:
        k[col] = k[col].fillna("")
    for col in ["way","osm_way","control_piece"]:
        k[col] = k[col].astype("Int64")
    return k,pd.read_csv(dst/"movements.csv")


def control(t,k,old,info):
    if k.duplicated(KEY).any():
        raise ValueError("Duplicate ID at one time")
    a,b = t.set_index(KEY),k.set_index(KEY)
    q = b.loc[a.index]
    if not np.array_equal(q[["x","y"]].to_numpy(),a[["x","y"]].to_numpy()):
        raise ValueError("Displaced baseline")
    if not q.class_name.equals(a.class_name):
        raise ValueError("Observation changed family")
    if not np.array_equal(q.control_piece.to_numpy(),a.piece.to_numpy()):
        raise ValueError("Control key mismatch")
    if len(old.merge(info,on=EVENT,validate="one_to_one"))!=len(old):
        raise ValueError("An original passage changed")
    for r in info.itertuples():
        path = k[k.piece.eq(r.piece)&k.source_frame.between(r.first,r.last)]
        if (len(path)!=r.samples or not path.track_id.eq(r.track_id).all()
                or not path.route.eq(r.origin+" > "+r.destination).all()
                or not path.source_frame.diff().dropna().eq(stride).all()):
            raise ValueError("Broken route")


def expand(t, votes):
    clip = int(t["clip"].iloc[0])
    u = recover(t,pd.read_csv(junction/"supplement.csv")) if clip==primary else t.copy()
    checks,details,logs = [],[],[]
    for arm in arms(t,votes):
        if arm.name==B and clip!=primary:
            continue
        evidence = Evidence(arm,clip)
        for hidden in [3,0]:
            for use_pixels in [False,True]:
                if not hidden and use_pixels:
                    u,x,a = extend(u,evidence)
                    details.append(x.assign(arm=arm.name))
                    logs.append(a.assign(arm=arm.name))
                else:
                    x,a = extension(u,evidence,hidden,use_pixels)
                checks.append(dict(clip=clip,arm=arm.name,hidden=hidden,image_check=use_pixels,
                            eligible=len(a),ends=int(a.accepted.gt(0).sum()) if len(a) else 0,
                            samples=len(x),outside=int(x.roi_px.lt(0).sum()) if len(x) else 0,
                            median_error=x.hidden_error.median() if len(x) and hidden else np.nan,
                            max_error=x.hidden_error.max() if len(x) and hidden else np.nan))
    orig = t.set_index(KEY).piece
    u["control_piece"] = orig.reindex(pd.MultiIndex.from_frame(u[KEY])).array
    return u,pd.DataFrame(checks),pd.concat(details,ignore_index=True),pd.concat(logs,ignore_index=True)


def assemble(t,votes,reference,old,dst):
    u,tests,extra,logs = expand(t,votes)
    k,info,roads = bind(u,votes,reference)
    directions = attach_motion(k,info,reference)
    control(t,k,old,info)
    info["original_crossing"] = pd.MultiIndex.from_frame(info[EVENT]).isin(
        pd.MultiIndex.from_frame(old[EVENT]))
    for arm in roads:
        q = k.map_link.eq(arm.name)
        s,r = arm.local(k.loc[q])
        k.loc[q,"arm_depth_px"] = s
        k.loc[q,"arm_offset_px"] = r
    keep = ("clip source_frame time_s track_id piece control_piece class_name source stage "
            "observed_id original_piece case detector_class crop confidence x y east north lon lat "
            "state link near_link direction travel approach osm_way road road_basis flow gate gate_flow "
            "route edge_road map_link map_flow map_approach support way motion motion_state motion_basis "
            "axis_motion cross_motion observed_motion observed_flow heading_deg speed_kmh speed_basis "
            "where basis measured_lane side reason map_part interior delta u section_m "
            "arm_depth_px arm_offset_px").split()
    print(int(k["clip"].iloc[0]),"positions",len(k),"original",len(t),"movements",len(info),
          "prior",len(old),"added",len(extra),"both legs",
          int((info.entry_samples.gt(0)&info.exit_samples.gt(0)).sum()),flush=True)
    for name,table in (("movements",info),("tail-controls",tests),("extensions",extra),
                       ("tail-decisions",logs),("motion-controls",directions)):
        write(table,dst/f"{name}.csv")
    write(k[keep],dst/"positions.csv.gz")


def main(folder):
    tables=inputs()
    votes=branch_offsets(tables)
    ref=pd.read_csv(REPLAY)
    original=pd.read_csv(BASE/"movements.csv")
    if not (folder/"branch-offsets.csv").exists():
        write(votes,folder/"branch-offsets.csv")
    else:
        pd.testing.assert_frame_equal(pd.read_csv(folder/"branch-offsets.csv"),votes)
    for clip in [primary,*sorted(set(tables)-{primary})]:
        dst=folder/str(clip)
        if (dst/"positions.csv.gz").exists():
            k,events=read(dst)
            control(tables[clip],k,original[original["clip"].eq(clip)],events)
            continue
        assemble(tables[clip],votes,ref,original[original["clip"].eq(clip)],dst)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=DEST)
    main(p.parse_args().out)
