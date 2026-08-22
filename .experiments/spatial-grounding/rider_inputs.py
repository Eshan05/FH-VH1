from pathlib import Path
import sys,json
import cv2
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
sys.path.insert(0,str(repo/'.experiments/ednet-tensorrt-cpp/python-packages'))
from video_intelligence import l1
import numpy as np
out=root/'rider-cache'
out.mkdir(exist_ok=True)
class Replay(l1.RoadUserDetector):
    def __init__(self):
        self.nms_iou=.5
        self.max_detections=800
        self._roi_mask_key=None
    def _infer(self,im):
        x,y,b,s,c=next(self.it)
        assert im.ctypes.data-frame.ctypes.data==y*frame.strides[0]+3*x
        return l1.DetectionSet(np.array(b,np.float32).reshape(-1,4),np.array(s,np.float32),np.array(c,np.int32))

polygons=l1.load_roi_polygons(str(repo/'configs/l1_rois.json'),'Intersection_Merged.MP4',3840,2160)
net=Replay()
frame=np.zeros((2160,3840,3),np.uint8)
def save(d,f):
    mask=d.classes==3
    np.save(out/f'{f}.npy',np.column_stack(((d.boxes[mask,:2]+d.boxes[mask,2:])/2,d.scores[mask])))
for p in sorted((root.parent/'tracking/merge/Intersection330').glob('*.json')):
    record=json.loads(p.read_text())
    net.it=iter(record['raw'])
    save(net.detect(frame,'tiled',1280,.2,'ownership',polygons),record['source'])
todo=[f for f in range(9890,10790,6) if not (out/f'{f}.npy').exists()]
if not todo:sys.exit()
net=l1.RoadUserDetector('ednet-trt',str(repo/'.experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine'),'0',1280,.15,.5,800,False)
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,todo[0])
for f in todo:
    while int(cap.get(1))<f:assert cap.grab()
    assert round(cap.get(1))==f
    ok,frame=cap.read()
    assert ok
    save(net.detect(frame,'tiled',1280,.2,'ownership',polygons),f)
    if (f-9890)%150==0:print(f,flush=True)
cap.release()
