from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
from video_intelligence import l1
import cv2
root=Path(__file__).parent
class Capture(l1.RoadUserDetector):
    def _infer(self,tile):
        y,b=divmod(tile.ctypes.data-frame.ctypes.data,frame.strides[0])
        d=super()._infer(tile)
        raw.append([b//3,y,d.boxes.tolist(),d.scores.tolist(),d.classes.tolist()])
        return d

net=Capture("ednet-trt",".experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine","0",1280,.15,.5,800,False)
for v,t,n in [("Intersection",330,25),("Multi_Road",120,25),("Intersection",120,50)]:
    folder=root/f"{v}{t}"
    folder.mkdir(exist_ok=True)
    path=Path(f"artifacts/originals/{v}_Merged.MP4")
    cap=cv2.VideoCapture(str(path))
    start=round(t*cap.get(cv2.CAP_PROP_FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    polygons=l1.load_roi_polygons("configs/l1_rois.json",path.name,3840,2160)
    for k in range(n):
        if k:
            for _ in range(5):assert cap.grab()
        ok,frame=cap.read()
        assert ok
        raw=[]
        d=net.detect(frame,"tiled",1280,.2,"ownership",polygons)
        (folder/f"{k+1:02d}.json").write_text(json.dumps(dict(source=start+k*6,raw=raw)))
        if k in [0,6,18,24]:print(v,t,k+1,len(d),flush=True)
    cap.release()
