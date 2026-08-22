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
marks=json.loads(Path('hold/marks.json').read_text())
for name,refs in marks.items():
    out=Path('hold')/name
    net=Replay()
    tracker=l1.make_tracker('fasttrack',.35,.15,30,'0')
    polygons=l1.load_roi_polygons('../../configs/l1_rois.json',name+'_Merged.MP4',3840,2160)
    raw={}
    baseline=[]
    ox,oy,r=(700,385,13) if name=='Intersection' else (800,715,7)
    for i,p in enumerate(sorted((Path('../tracking/merge')/(name+'120')).glob('*.json'))[:25]):
        net.it=iter(json.loads(p.read_text())['raw'])
        d=net.detect(frame,'tiled',1280,.2,'ownership',polygons)
        raw[i*6]=np.array([[(a+u)/2,(b+v)/2,q] for (a,b,u,v),q,c in zip(d.boxes,d.scores,d.classes) if c==3 and q>.15])
        for t in l1.update_tracker(tracker,d,frame,l1.EDNET_CANONICAL_NAMES):
            if t.class_id==3:baseline.append([i*6,t.track_id,(t.x1+t.x2)/2,(t.y1+t.y2)/2])
    orig=pd.DataFrame(baseline,columns=['frame','id','x','y'])
    linked=link(raw)
    audit=[]
    for kind,data in [('original',orig),('motion',linked)]:
        data.x=data.x/2-ox
        data.y=data.y/2-oy
        data.to_csv(out/(kind+'.csv'),index=False)
        for j in range(5):
            labels=[k for k,v in refs.items() if v[j]]
            pts=np.array([refs[k][j] for k in labels])
            group=data[data.frame==36*j]
            dist=np.linalg.norm(pts[:,None]-group[['x','y']].to_numpy()[None],axis=2)
            match=dict(zip(*linear_sum_assignment(np.where(dist<=r,dist,1e5))))
            for a,key in enumerate(labels):
                hit=a in match and dist[a,match[a]]<=r
                audit.append([key,j*6,kind,int(group.iloc[match[a]].id) if hit else 0])
    result=pd.DataFrame(audit,columns=['rider','index','method','id'])
    result.to_csv(out/'audit.csv',index=False)
    print(name,result.pivot(index=['rider','method'],columns='index',values='id').fillna(-1).astype(int).to_string())
