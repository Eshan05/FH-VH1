import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from motion_rule import link
sys.path.insert(0,str(Path.cwd().parents[1]))
from video_intelligence import l1
from scipy.optimize import linear_sum_assignment
frame=np.zeros((2160,3840,3),np.uint8)
class Replay(l1.RoadUserDetector):
    def __init__(self):
        self.nms_iou=.5
        self.max_detections=800
        self._roi_mask_key=None
    def _infer(self,im):
        x,y,b,s,c=next(self.it)
        assert im.ctypes.data-frame.ctypes.data==y*frame.strides[0]+3*x
        return l1.DetectionSet(np.array(b,np.float32).reshape(-1,4),np.array(s,np.float32),np.array(c,np.int32))
for name,start in [('Multi_Road',0),('Intersection',25)]:
    out=Path('gap')/('Fresh' if start else name)
    out.mkdir(exist_ok=True,parents=True)
    net=Replay()
    polygons=l1.load_roi_polygons('../../configs/l1_rois.json',name+'_Merged.MP4',3840,2160)
    raw={}
    ox,oy=(700,385) if start else (800,715)
    for i,p in enumerate(sorted((Path('../tracking/merge')/(name+'120')).glob('*.json'))[start:start+25]):
        net.it=iter(json.loads(p.read_text())['raw'])
        d=net.detect(frame,'tiled',1280,.2,'ownership',polygons)
        raw[i*6]=np.array([[(a+u)/2,(b+v)/2,q] for (a,b,u,v),q,c in zip(d.boxes,d.scores,d.classes) if c==3 and q>.15])
    np.savez(out/'raw.npz',**{str(f):v for f,v in raw.items()})
    if start:
        d=link(raw)
        d.x=d.x/2-ox
        d.y=d.y/2-oy
        d.to_csv(out/'motion.csv',index=False)
    else:
        for f in [48,54,60,90,96,102,108]:
            xy=raw[f][:,:2]/2-[ox,oy]
            print(f,xy[(xy[:,0]>90)&(xy[:,0]<210)&(xy[:,1]>0)&(xy[:,1]<100)].round(1).tolist())
