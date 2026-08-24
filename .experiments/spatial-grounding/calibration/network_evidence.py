"""Network evidence. See README.md for study names."""

import argparse
import json
import cv2
import numpy as np
import pandas as pd
from approach_views import images, repo, transform, PPM
from continuity_base import clips, stride
from network_base import A, B, DEST, arms, branch_offsets, inputs, width_prior, KEY, assign_pieces, BASE, REPLAY, bind, junction, primary, recover, attach_motion
from approach_routes import continue_flow, displacement
from junction_geometry import flow_points, match
from collections import defaultdict
from pathlib import Path

# --- network_crops ---
# Native, unmasked side-road crops for the L4 continuation check, no tracker changes.


CACHE = DEST / "crops"


def crop_bounds(mat, road, shape, size):
    h,w = shape[:2]
    if min(h,w)<size:
        raise ValueError("Detector needs a full native tile")
    centre = road.axis[len(road.axis)//3]
    x,y = transform(np.linalg.inv(mat),[centre])[0]
    left,top = np.clip(np.rint([x,y])-size//2,0,[w-size,h-size]).astype(int)
    return left, top


def capture(clip, road, cfg, detector, roi):
    records = []
    w = width_prior()
    size = cfg["image_size"]
    times = []
    for f,raw in images(clip.frames):
        mat = clip.matrix(f)
        x,y = crop_bounds(mat,road,raw.shape,size)
        tile = np.ascontiguousarray(raw[y:y+size,x:x+size])
        boxes = detector._infer(tile)
        times.append(f)
        if not len(boxes):
            continue
        centres = boxes.boxes.reshape(-1,2,2).mean(axis=1)+[x,y]
        xy = transform(mat,centres)
        g = pd.DataFrame(xy,columns=["x","y"])
        s,r = road.local(g)
        for i in g.index[s.between(-w,3*w)&r.abs().le(road.half+.5*w)]:
            name = detector.names[boxes.classes[i]]
            if name in ("person","bicycle"):
                continue
            left,top,right,bottom = boxes.boxes[i]
            cx,cy = centres[i]
            edge = min(left,top,size-right,size-bottom)
            margin = max(cv2.pointPolygonTest(p,(float(cx),float(bottom+y)),True) for p in roi)
            records.append([f,i,name,boxes.scores[i],*xy[i],edge,margin,x+left,y+top,x+right,y+bottom])
        if len(times)%100==0:
            print(clip.name,road.name,len(times),"frames",flush=True)
    if times!=list(clip.frames):
        raise ValueError("Incomplete frame decode")
    result = pd.DataFrame(records,columns="source_frame box kind score x y edge roi_px x1 y1 x2 y2".split())
    return result


def run(arm, selection):
    jobs = [(c,CACHE/f"{arm}-{c.name}.csv") for c in clips() if not selection or c.name in selection]
    if not jobs or (selection and set(selection)!={c.name for c,_ in jobs}):
        raise ValueError("Unknown clip")
    todo = [(c,p) for c,p in jobs if not p.exists()]
    if not todo:
        print("Already captured.")
        return
    # Loading the detector can replace cv2.imread with a wrapper returning
    # H x W x 1 for grayscale. Resolve the 2-D survey before that import.
    tables = inputs()
    votes = branch_offsets(tables)
    roads = {c.name:next(a for a in arms(tables[c.name],votes) if a.name==arm)
             for c,_ in todo}
    from video_intelligence import l1
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    cfg = json.loads((repo/"artifacts/pybench/trtIntersection120/summary.json").read_bytes())["config"]
    model = repo/cfg["model"]
    if not model.is_file() or cfg["backend"]!="ednet-trt":
        raise ValueError("Missing local engine")
    roi = l1.load_roi_polygons(str(repo/cfg["roi_config"]),"Intersection_Merged.MP4",3840,2160)
    det = l1.RoadUserDetector(cfg["backend"],str(model),cfg["device"],cfg["image_size"],
                              cfg["confidence"],cfg["nms_iou"],800,cfg["fp16"])
    CACHE.mkdir(parents=True,exist_ok=True)
    for c,dst in todo:
        data = capture(c,roads[c.name],cfg,det,roi)
        with dst.open("x",newline="") as file:
            data.to_csv(file,index=False)
        print(dst.name,len(data),"boxes;",int(data.roi_px.lt(0).sum()),"outside prior ROI",flush=True)


def run_network_crops():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=[A,B])
    parser.add_argument("clip",type=int,nargs="*")
    args = parser.parse_args()
    run(args.arm,args.clip)


# --- network_flow ---
# Bidirectional image checks, measured independently of detector-to-detector distance.


def family(name):
    return "large" if name in ("bus", "car", "truck", "van") else name


def centres(name, clip):
    data = pd.read_csv(CACHE / f"{name}-{clip}.csv")
    data = data[(data.score >= .35) & (data.edge > 3)].copy()
    data["family"] = data.kind.map(family)
    # Some boxes are scored for several classes. Treat near-coincident
    # centres of the same family as a single detection.
    rows = []
    for _, g in data.sort_values("score", ascending=False).groupby(["source_frame", "family"]):
        kept = []
        for r in g.itertuples():
            if not any(np.hypot(r.x-x,r.y-y) < 4 for x,y in kept):
                rows.append(r.Index)
                kept.append((r.x,r.y))
    return data.loc[rows]


def check(a, b, g, offset, sign):
    for r in g.itertuples():
        x, y = np.rint([r.x,r.y]-offset).astype(int)
        radius = 20 if r.family == "large" else 12
        dx,dy = match(a,b,x,y,radius)
        # The foreground can be smaller than the matching patch. A
        # majority of consistent, reversible keypoints is another witness.
        pts = flow_points(a,x,y,radius//2,radius//2)
        q, mask = continue_flow(a,b,pts)
        u,v,n = displacement(pts,q,mask)
        yield [r.source_frame, r.box, sign, dx, dy, u, v, n]


def motion(clip, data):
    points = data[["x","y"]].values
    margin = 6*PPM
    corner = np.floor(points.min(axis=0)-margin).astype(int)
    dims = tuple(np.ceil(points.max(axis=0)+margin-corner).astype(int))
    trans = np.eye(3)
    trans[:2,2] = -corner
    by_frame = dict(list(data.groupby("source_frame")))
    empty = data.iloc[:0]
    pairs = []
    prev = None
    times = []
    for f,raw in images(clip.frames):
        mat = trans @ clip.matrix(f)
        next_img = cv2.cvtColor(cv2.warpPerspective(raw,mat,dims),cv2.COLOR_BGR2GRAY)
        if prev is not None:
            if f-times[-1] != stride:
                raise ValueError("Different frame stride")
            pairs.extend(check(prev,next_img,by_frame.get(f-stride,empty),corner,1))
            pairs.extend(check(next_img,prev,by_frame.get(f,empty),corner,-1))
        prev = next_img
        times.append(f)
    if times!=list(clip.frames):
        raise ValueError("Incomplete decode")
    return pd.DataFrame(pairs,columns="source_frame box sign dx dy u v points".split())


def flow_run(arm):
    cv2.setNumThreads(2)
    for c in clips():
        dst = CACHE / f"flow-{arm}-{c.name}.csv"
        if dst.exists() or not (CACHE / f"{arm}-{c.name}.csv").exists():
            continue
        d = centres(arm,c.name)
        df = motion(c,d)
        with dst.open("x",newline="") as file:
            df.to_csv(file,index=False,float_format="%.5f")
        print(dst.name,len(df),"checks;",df.dx.notna().sum(),"patches;",df.u.notna().sum(),"flow")


def run_network_flow():
    p = argparse.ArgumentParser()
    p.add_argument("arm",choices=[A,B])
    flow_run(p.parse_args().arm)


# --- network_tail ---
# Conservative continuation at a free track end. No interpolation, gap filling or ID joins.


CLEARANCE = 24
HIT = 10
HISTORY = 4


def within(a, b):
    return np.hypot(a.x-b.x,a.y-b.y)


class Evidence:
    def __init__(self, arm, clip):
        self.arm = arm
        c = centres(arm.name,clip)
        c["s"],c["r"] = arm.local(c)
        self.crops = defaultdict(list)
        for r in c[c.r.abs()<arm.half].itertuples():
            self.crops[r.source_frame].append(r)
        d = pd.read_csv(CACHE/f"flow-{arm.name}-{clip}.csv")
        self.flow = {(v.source_frame,v.box,v.sign): v for v in d.itertuples()}

    def anchor(self, r, kind):
        hits = [c for c in self.crops[r.source_frame] if c.family == kind and within(c,r)<=HIT]
        return hits[0] if len(hits)==1 else None

    def verify(self, a, b, step):
        """Look up both directions of the raw-image test on the proposed centres."""
        residual = []
        for p,q,sign in ((a,b,step),(b,a,-step)):
            r = self.flow.get((p.source_frame,p.box,sign))
            if r is None:
                continue
            for dx,dy in ((r.dx,r.dy),(r.u,r.v)):
                if np.isfinite(dx):
                    residual.append(np.hypot(p.x+dx-q.x,p.y+dy-q.y))
        return min(residual, default=np.inf)

    def propose(self, context, step, occupied, limit=None, check=True):
        kind = family(context[-1].class_name)
        if sum(family(r.class_name)==kind for r in context)<HISTORY-1:
            return [], "class"
        anchors = [self.anchor(r,kind) for r in context]
        a = anchors[-1]
        if a is None or sum(b is not None for b in anchors)<HISTORY-1:
            return [], "overlap"
        xy = [np.array([r.x,r.y]) for r in context]
        result = []
        while limit is None or len(result)<limit:
            f = a.source_frame+step*stride
            velocity = np.median(np.diff(xy[-HISTORY:],axis=0),axis=0)
            x,y = xy[-1]+velocity
            hits = [c for c in self.crops[f] if c.family==kind and np.hypot(c.x-x,c.y-y)<=14]
            if len(hits)!=1:
                return result, "ambiguous" if hits else "no centre"
            b = hits[0]
            if b.s-a.s < -2 or b.s < context[-1].s-2:
                return result, "reverse"
            if any(within(b,c)<=CLEARANCE for c in occupied.get(f,())):
                return result, "occupied"
            error = self.verify(a,b,step)
            if check and error>8:
                return result, "image"
            xy.append(np.array([b.x,b.y]))
            result.append((b,error))
            a = b
        return result,"limit"


def endpoints(t, arm, hide=0):
    """Each direction gets only the piece touching the global end of this ID."""
    z = t.copy()
    z["s"],z["r"] = arm.local(t)
    for step in (-1,1):
        h = z if step==1 else z.iloc[::-1]
        ends = h.groupby("track_id",sort=False).tail(HISTORY+hide)
        for tid,g in ends.groupby("track_id",sort=False):
            if len(g)<HISTORY+hide or g.piece.nunique()!=1:
                continue
            q = list(g.itertuples())
            a,b = q[0],q[HISTORY-1]
            if not (-.55*width_prior()<=b.s<2.5*width_prior() and abs(b.r)<arm.half):
                continue
            if b.s-a.s < .10*width_prior() or abs(b.r-a.r)>1.2*(b.s-a.s):
                continue
            yield tid,step,q[:HISTORY],q[HISTORY:]


def extension(t, evidence, hide=0, check=True):
    occ = defaultdict(list)
    for c in t[["source_frame","x","y","track_id"]].itertuples():
        occ[c.source_frame].append(c)
    plans = []
    candidates = defaultdict(list)
    for tid,sign,ctx,targets in endpoints(t,evidence.arm,hide):
        taken = occ
        if targets:
            taken = {r.source_frame:[p for p in occ[r.source_frame] if p.track_id!=tid] for r in targets}
        seq,stop = evidence.propose(ctx,sign,taken,hide or None,check)
        for p,_ in seq:
            candidates[p.source_frame].append((tid,p))
        plans.append((tid,sign,ctx,targets,seq,stop))

    rows = []
    audit = []
    for tid,sign,ctx,targets,proposed,reason in plans:
        last = ctx[-1]
        ok = []
        for p,error in proposed:
            if any(t!=tid and within(p,b)<=CLEARANCE for t,b in candidates[p.source_frame]):
                reason = "contested"
                break
            ok.append((p,error))
        if len(ok)<2 or ok[-1][0].s-last.s<.075*width_prior():
            ok = []
        for i,(p,error) in enumerate(ok):
            rows.append(dict(clip=last.clip, track_id=tid, source_frame=p.source_frame,
                             x=p.x,y=p.y, class_name=p.kind, detector_class=p.kind,
                             source="detector", stage="arm crop", confidence=p.score,
                             box=p.box, roi_px=p.roi_px, image_error=error,
                             step=sign,anchor_frame=last.source_frame,
                             hidden_error=within(p,targets[i]) if targets else np.nan))
        audit.append(dict(clip=last.clip,track_id=tid,step=sign,anchor=last.source_frame,
                          class_name=last.class_name,offered=len(proposed),accepted=len(ok),stop=reason))
    return pd.DataFrame(rows),pd.DataFrame(audit)


def extend(t, evidence):
    extra, trace = extension(t,evidence)
    if not len(extra):
        return t.copy(),extra,trace
    if not t.merge(extra,how="inner",on=KEY).empty:
        raise ValueError("Would replace observations")
    fields = [c for c in extra if c in t]
    joined = assign_pieces(pd.concat([t,extra[fields]],ignore_index=True))
    if joined.piece.nunique()!=t.piece.nunique():
        raise ValueError("Would join across a gap or add a free ID")
    return joined,extra,trace


def run_network_tail():
    tables = inputs()
    votes = branch_offsets(tables)
    for clip,t in tables.items():
        evidence = Evidence(next(arms(t,votes)),clip)
        for hidden in (3,0):
            for enabled in (False,True):
                e,trace = extension(t,evidence,hidden,enabled)
                print(clip,"hide",hidden,"flow",enabled,len(trace),len(e),
                      e.track_id.nunique() if len(e) else 0,
                      int(e.roi_px.lt(0).sum()) if len(e) else 0,
                      round(e.hidden_error.max(),2) if len(e) and hidden else "-")
                if clip==330 and not hidden and enabled:
                    print(trace.groupby("stop").size().to_dict())
                    print(e.groupby("track_id").size().to_dict())


# --- network_build ---
# Freeze a new evidence table for each local window. No detector call on import.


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


def run_network_build():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=DEST)
    main(p.parse_args().out)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "network_crops": run_network_crops,
        "network_flow": run_network_flow,
        "network_tail": run_network_tail,
        "network_build": run_network_build,
    })
