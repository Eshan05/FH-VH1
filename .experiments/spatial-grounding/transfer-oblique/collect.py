import sys,json,cv2,numpy as np
from pathlib import Path
from collections import Counter,defaultdict
out=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(out.parent/"calibration")]
sys.path.append(str(Path(".experiments/ednet-tensorrt-cpp/python-packages").resolve()))
from video_intelligence import l1
from approach_views import register,S,T
cv2.setNumThreads(2)
cfg=json.loads(Path("artifacts/pybench/trtIntersection120/summary.json").read_text())["config"]
if __name__=="__main__":
    det=l1.RoadUserDetector(cfg["backend"],cfg["model"],"0",1280,.15,.5,800,False)
def multi(start=94*30,stop=9140):
    c=cv2.VideoCapture("artifacts/originals/Multi_Road_Merged.MP4")
    c.set(1,start)
    ref=cv2.imread(str(out/"m0.jpg"),0)
    mask=np.zeros_like(ref)
    mask[105:408,110:540]=255
    mask[180:350,278:450]=0
    mask[0:194,315:435]=0
    pts=cv2.goodFeaturesToTrack(ref,400,.01,6,mask=mask)
    for f in range(start,stop,6):
        ok,a=c.read()
        assert ok
        for _ in range(5):c.grab()
        gray=cv2.cvtColor(a[320:960,2400:3040],cv2.COLOR_BGR2GRAY)
        v,good,_=cv2.calcOpticalFlowPyrLK(ref,gray,pts,None)
        valid=good.ravel().astype(bool)
        fit=valid & (np.arange(len(pts))%3!=0)
        hold=valid & ~fit
        h,inliers=cv2.estimateAffinePartial2D(v[fit],pts[fit],ransacReprojThreshold=2)
        err=np.linalg.norm(cv2.transform(v[hold],h)-pts[hold],axis=2)
        shift=np.array([[1,0,-2400],[0,1,-320],[0,0,1]])
        yield f,a,np.vstack([h,[0,0,1]])@shift,int(inliers.sum()),float(np.median(err))
    c.release()
early=sys.argv[1:]==["--early"]
extended=early or sys.argv[1:]==["--extended"]
for key in ((["I"] if extended else ["M","I"]) if __name__=="__main__" else []):
    seq=multi() if key=="M" else register(list(range(230*30,276*30,6)) if early else list(range(276*30,11971 if extended else 330*30,6)))
    x,y=(2080,0) if key=="M" else (2560,0)
    tracker=l1.make_tracker("fasttrack",.35,.15,30,"0")
    votes=defaultdict(Counter);ids={}
    with (out/(("early" if early else "extended" if extended else key)+".jsonl")).open("x") as fp:
        for f,a,h,n,err in seq:
            img=a[y:y+1280,x:x+1280].copy()
            d=det.detect(img,"full",1280,.2,"ownership",[])
            tracks=l1.update_tracker(tracker,d,img,l1.EDNET_CANONICAL_NAMES)
            tracks=l1.compact_track_ids(l1.smooth_track_classes(tracks,votes),ids)
            rows=[[int(v.track_id),l1.EDNET_CANONICAL_NAMES[v.class_id],x+(v.x1+v.x2)/2,y+(v.y1+v.y2)/2] for v in tracks]
            raw=((d.boxes[:,:2]+d.boxes[:,2:])/2+[x,y]).tolist()
            print(json.dumps([f,h.tolist(),int(n),float(err),rows,raw]),file=fp,flush=True)
            if f%900==0:print(key,f,flush=True)
