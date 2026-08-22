"""Offline east approach audit for Intersection_Merged, frames 9890:10789."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LANES = ("median", "outer")
COLORS = ((200, 229, 50), (43, 182, 255))
FRAMES = range(9890, 10789, 6)
# Reference crop: original [0:1000,2400:3840] scaled to 864 x 600.
# Interpolate visible dashed paint. Offset bounds approximate roof-centre
# corridors, not physical lane widths. Exclude shoulder and junction flare.
X = [320, 450, 600, 725]
Y = [392, 310, 220, 139]


def lane(x, y):
    delta = y - np.interp(x, X, Y)
    if not X[0] <= x <= X[-1] or not -66 <= delta <= 47:
        return None
    return LANES[int(delta >= 0)]


def chains(rows):
    """Longest adjacent stopped run, interrupted by moving cars or a large gap."""
    best, run = [], []
    prev = None
    for r in rows.sort_values("x").itertuples():
        if not r.held or (prev is not None and r.x - prev > 95):
            run = []
        if r.held:
            run.append(r.track_id)
            if len(run) > len(best):
                best = run.copy()
        prev = r.x
    return best if len(best) >= 2 else []


def measure(data):
    cars = data[data.kinematics_valid & data.class_name.isin(["car","van","bus","truck"])].copy()
    # Back-project the detection centre with the L2 local translation correction.
    cars["x"] = .6 * (cars.projection_x - 2400)
    cars["y"] = .6 * (cars.projection_y + cars.center_y - cars.bottom_y)
    cars["lane"] = [lane(x,y) for x,y in zip(cars.x,cars.y)]
    cars = cars.dropna(subset=["lane"]).sort_values(["track_id","source_frame"])
    new = (cars.track_id.ne(cars.track_id.shift()) | cars.lane.ne(cars.lane.shift())
           | cars.source_frame.diff().ne(6) | cars.speed_kmh.gt(1.5)
           | cars.speed_kmh.shift().gt(1.5))
    cars["held"] = (cars.groupby(new.cumsum()).cumcount() >= 10) & cars.speed_kmh.le(1.5)
    # Require 11 consecutive slow samples, including the start of the run.
    cars["crossing"] = (cars.x.lt(500) & cars.x.shift().ge(500) &
                        cars.track_id.eq(cars.track_id.shift()) &
                        cars.source_frame.diff().eq(6) & cars.lane.eq(cars.lane.shift()))
    cars["crossing"] &= cars.groupby("track_id").crossing.cumsum().eq(1)
    return cars


def draw(img, text, x, y, color=(245,245,245), size=.58):
    cv2.putText(img, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def render(root, out):
    out.mkdir(parents=True, exist_ok=False)
    data = pd.read_csv(root / "kinematics.csv")
    if sorted(data.source_frame.unique()) != list(FRAMES) or data.video.unique().tolist()!=["Intersection_Merged.MP4"]:
        raise ValueError("Expected all 150 samples from the 330s Intersection run")
    cars = measure(data)
    cars.to_csv(out / "assignments.csv",index=False)
    audit = json.loads(Path("configs/l3_baner_visible.json").read_text())["samples"]
    checks = {s["frame"]:s for s in audit}
    cap = cv2.VideoCapture("artifacts/originals/Intersection_Merged.MP4")
    cap.set(1,FRAMES.start)
    writer = cv2.VideoWriter(str(out/"lane_raw.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30000/6006,(1600,900))
    if not writer.isOpened():
        raise RuntimeError("Video writer unavailable")
    records = []
    counts = dict.fromkeys(LANES,0)
    for f in FRAMES:
        ok, raw = cap.read()
        if not ok:
            raise RuntimeError(f"Missing source frame {f}")
        for _ in range(5):
            cap.grab()
        frame = cars[cars.source_frame==f]
        canvas = np.full((900,1600,3),(30,26,21),np.uint8)
        crop = cv2.resize(raw[:1000,2400:],(1152,800))
        if f in checks:
            cv2.imwrite(str(out/f"raw_{f}.jpg"),crop)
        # Draw reference corridors in the current frame using local camera drift.
        local = data[(data.source_frame==f) & (data.center_x>2400) & (data.center_y<1000)]
        dx = (local.bottom_x-local.projection_x).median()
        dy = (local.bottom_y-local.projection_y).median()
        def point(x,y):
            return (round(x*4/3+dx*.8),round(y*4/3+dy*.8))
        for offset in (-66,0,47):
            pts=np.array([point(x,y+offset) for x,y in zip(X,Y)])
            cv2.polylines(crop,[pts],False,(240,245,245),2 if not offset else 1,cv2.LINE_AA)
        cv2.line(crop,point(500,214),point(500,327),(90,245,130),3)
        draw(canvas,"BANER ROAD   /   EAST APPROACH",26,48,size=.85)
        draw(canvas,f"SOURCE  {f*1001/30000:.2f} s     /     FRAME {f}",740,46)
        draw(canvas,"LANE OBSERVATIONS",1180,48,size=.78)
        for i,name in enumerate(LANES):
            part = frame[frame.lane==name]
            group = chains(part)
            counts[name] += int(part.crossing.sum())
            ref = len(checks[f][name]) if f in checks else None
            records.append(dict(frame=f,lane=name,visible_tracks=len(part),manual=ref,
                                crossings=counts[name],held_chain=len(group),ids=" ".join(map(str,group))))
            color = COLORS[i]
            y = 130+i*255
            draw(canvas,name.upper()+" SIDE",1180,y,color,.74)
            draw(canvas,f"{len(part)} in view",1180,y+57,size=1)
            draw(canvas,f"{counts[name]} gate crossings",1180,y+104)
            draw(canvas,f"{len(group)} in stopped chain",1180,y+144)
            for r in part.itertuples():
                p = (round(.8*(r.center_x-2400)),round(.8*r.center_y))
                cv2.circle(crop,p,9,(20,20,20),-1)
                cv2.circle(crop,p,6,color,-1)
                if r.track_id in group:
                    cv2.circle(crop,p,13,(30,50,255),3)
                cv2.putText(crop,str(r.track_id),(p[0]+10,p[1]-6),0,.49,(0,0,0),3,16)
                draw(crop,str(r.track_id),p[0]+10,p[1]-6,color,.49)
        canvas[75:875,:1152]=crop
        for i,line in enumerate(["Cars, vans, buses and trucks","Green gate: leftward passes","Stopped: <=1.5 km/h for 2 s","Chain: adjacent stopped IDs","Not a verified full queue"]):
            draw(canvas,line,1180,655+i*45,(195,205,210))
        if f in checks:
            cv2.imwrite(str(out/f"overlay_{f}.jpg"),canvas)
        writer.write(canvas)
    writer.release()
    cap.release()
    result=pd.DataFrame(records)
    result.to_csv(out/"lanes.csv",index=False)
    print(result.dropna().to_string(index=False))
    print(result.groupby("lane").agg({"visible_tracks":["min","median","max"],"crossings":"max","held_chain":"max"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    render(args.root,args.out)
