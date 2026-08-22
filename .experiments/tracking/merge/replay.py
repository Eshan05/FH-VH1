import sys,json,csv
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from video_intelligence import l1
root=Path(__file__).parent
class Replay(l1.RoadUserDetector):
    def __init__(self):
        self.nms_iou=.5
        self.max_detections=800
        self._roi_mask_key=None
    def _infer(self,im):
        x,y,b,s,c=next(self.it)
        assert im.ctypes.data-frame.ctypes.data==y*frame.strides[0]+3*x
        return l1.DetectionSet(np.array(b,np.float32).reshape(-1,4),np.array(s,np.float32),np.array(c,np.int32))
    def _merge(self,batches,w,h):
        self.batches=batches
        return super()._merge(batches,w,h)
def merge(d,groups,method):
    if method=='base':return d
    b=d.boxes.copy()
    idx=np.arange(len(d))
    if method.startswith('bus'):idx=idx[d.classes==4]
    a=b[idx]
    area=np.prod(a[:,2:]-a[:,:2],axis=1)
    overlap=np.minimum(a[:,None,2:],a[None,:,2:])-np.maximum(a[:,None,:2],a[None,:,:2])
    ios=np.maximum(overlap,0).prod(axis=2)/np.maximum(np.minimum(area[:,None],area[None,:]),1e-6)
    same=d.classes[idx,None]==d.classes[idx][None,:]
    if method=='cross':
        origin={tuple(box):k for k,g in enumerate(groups) for box in np.minimum(g.boxes,[3839,2159,3839,2159])}
        keys=np.array([origin[tuple(box)] for box in a])
        same &= keys[:,None]!=keys[None,:]
    keep=np.ones(len(d),bool)
    for u,v in zip(*np.where(np.triu(same & (ios>=float(method[-2:])/100 if method!='cross' else ios>=.60),1))):
        i,j=idx[u],idx[v]
        if not (keep[i] and keep[j]): continue
        keep[j]=False
        if 'suppress' not in method:
            b[i,:2]=np.minimum(b[i,:2],b[j,:2])
            b[i,2:]=np.maximum(b[i,2:],b[j,2:])
    if method.startswith('pre'):return b,keep
    return l1.DetectionSet(b[keep],d.scores[keep],d.classes[keep])
# FastTrack ignores pixels. Verify replay against the saved real-frame CSV before comparisons.
frame=np.zeros((2160,3840,3),np.uint8)
for name,count,source in [('Intersection330',25,'reuse/Intersection330-full'),('Multi_Road120',25,'trtMulti_Road120'),('Intersection120',50,'trtIntersection120')]:
    paths=sorted((root/name).glob('*.json'))
    assert len(paths)==count,(name,len(paths))
    ref=list(csv.DictReader((root.resolve().parents[2]/'artifacts/pybench'/source/'tracks.csv').open()))
    polygons=l1.load_roi_polygons('configs/l1_rois.json',ref[0]['video'],3840,2160)
    net=Replay()
    inputs=[]
    for p in paths:
        item=json.loads(p.read_text())
        net.it=iter(item['raw'])
        d=net.detect(frame,'tiled',1280,.2,'ownership',polygons)
        inputs.append((d,net.batches))
    allruns={}
    for m in ['base','cross','all60','bus60','bus50','bus-suppress60','bus-suppress50','pre60','pre70','pre80','preLarge70']:
        tracker=l1.make_tracker('fasttrack',.35,.15,30,'0')
        scores=defaultdict(Counter)
        public={}
        rows=[]
        removed=0
        for f,(d,groups) in enumerate(inputs,1):
            # Merge bus proposals in descending confidence order before ordinary NMS.
            if m.startswith('pre'):
                boxes=np.concatenate([g.boxes for g in groups])
                scores0=np.concatenate([g.scores for g in groups])
                classes=np.concatenate([g.classes for g in groups])
                ids=np.flatnonzero(classes==4)
                if 'Large' in m:
                    ids=ids[np.prod(boxes[ids,2:]-boxes[ids,:2],axis=1)>=.01*1280**2]
                ids=ids[np.argsort(-scores0[ids])]
                keep=np.ones(len(classes),bool)
                boxes[ids],keep[ids]=merge(l1.DetectionSet(boxes[ids],scores0[ids],classes[ids]),groups,m)
                new=l1.filter_to_roi(net._merge([l1.DetectionSet(boxes[keep],scores0[keep],classes[keep])],3840,2160),polygons)
            else:
                new=merge(d,groups,m)
            removed+=len(d)-len(new)
            tracks=l1.update_tracker(tracker,new,frame,l1.EDNET_CANONICAL_NAMES)
            for t in l1.compact_track_ids(l1.smooth_track_classes(tracks,scores),public):
                rows.append([f,t.track_id,t.class_id,*[float(f'{v:.2f}') for v in (t.x1,t.y1,t.x2,t.y2)]])
        if m=='base':
            expected=[[float(r[k]) for k in ('processed_frame','track_id','class_id','x1','y1','x2','y2')] for r in ref]
            assert rows==expected,(name,len(rows),len(expected))
        allruns[m]=rows
        target=[r for r in rows if r[2]==4 and 3300<(r[3]+r[5])/2<3590 and 245<(r[4]+r[6])/2<450] if name=='Intersection330' else []
        print(name,m,removed,len(public),len(rows),dict(Counter(r[1] for r in target)),len(set(r[0] for r in target)),flush=True)
    (root/(name+'.json')).write_text(json.dumps(allruns))
