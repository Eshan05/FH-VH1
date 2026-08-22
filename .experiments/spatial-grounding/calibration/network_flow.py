"""Bidirectional image checks, measured independently of detector-to-detector distance."""
import argparse

import cv2
import numpy as np
import pandas as pd

from approach_verify import continue_flow, displacement
from approach_views import PPM, images
from continuity_source import clips, stride
from junction_motion import flow_points
from junction_patch import match
from network_crops import A, B, CACHE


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


def run(arm):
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


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm",choices=[A,B])
    run(p.parse_args().arm)
