import sys,json,cv2
from pathlib import Path
from collections import Counter,defaultdict
out=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.append(str(Path(".experiments/ednet-tensorrt-cpp/python-packages").resolve()))
from video_intelligence import l1
cv2.setNumThreads(2)
cfg=json.loads(Path("artifacts/pybench/trtIntersection120/summary.json").read_text())["config"]
det=l1.RoadUserDetector(cfg["backend"],cfg["model"],"0",1280,.15,.5,800,False)
for i,t in enumerate([128,153,286,42,240]):
    dest=out/f"five-{i}.json"
    if dest.exists():continue
    name="Multi_Road" if i in (0,4) else "Intersection"
    path=Path("artifacts/originals")/(name+"_Merged.MP4")
    cap=cv2.VideoCapture(str(path))
    roi=l1.load_roi_polygons(Path(cfg["roi_config"]),path.name,int(cap.get(3)),int(cap.get(4)))
    tracker=l1.make_tracker("fasttrack",.35,.15,30,"0")
    votes=defaultdict(Counter)
    ids={}
    rows={}
    cap.set(1,round(t*cap.get(5))-30)
    for f in range(-30,151,6):
        ok,a=cap.read()
        assert ok
        for _ in range(5):cap.grab()
        d=det.detect(a,"tiled",1280,.2,"ownership",roi)
        tracks=l1.update_tracker(tracker,d,a,l1.EDNET_CANONICAL_NAMES)
        tracks=l1.compact_track_ids(l1.smooth_track_classes(tracks,votes),ids)
        rows[f]=[[int(v.track_id),l1.EDNET_CANONICAL_NAMES[v.class_id],v.x1,v.y1,v.x2,v.y2] for v in tracks]
    cap.release()
    dest.write_text(json.dumps(rows))
    print(i,sum(map(len,rows.values())),flush=True)
