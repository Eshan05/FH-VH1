"""Native, unmasked side-road crops for the L4 continuation check, no tracker changes."""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from approach_views import images, repo, transform
from continuity_source import clips
from network_links import A, B, DEST, arms, branch_offsets, inputs, width_prior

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


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=[A,B])
    parser.add_argument("clip",type=int,nargs="*")
    args = parser.parse_args()
    run(args.arm,args.clip)
