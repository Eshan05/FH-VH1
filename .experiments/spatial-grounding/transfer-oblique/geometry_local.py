from pathlib import Path
import sys,json,cv2,numpy as np
from types import SimpleNamespace
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/"calibration"))
from network_queues import QueueStream, TO_EN, transform, table, pd
from approach_views import T,S
# Image coordinates within the frame-zero 640 crop. Cut at the roof and the median nose.
quad=np.float32([[294,339],[336,339],[382,260],[349,260]])
def projection(width,length):
    return cv2.getPerspectiveTransform(quad,np.float32([[0,0],[width,0],[width,length],[0,length]]))
def stream(key,width=10.5,length=40,factory=lambda:QueueStream(1)):
    s=factory()
    if key=="M":
        s.lanes=[]
        for i in range(3):
            lo,hi=width*i/3,width*(i+1)/3
            axis=np.array([[(lo+hi)/2,0],[(lo+hi)/2,length]])
            b=SimpleNamespace(key=f"strip-{i}",axis=axis,width=hi-lo)
            s.lanes.append((b,np.float32([[lo,0],[hi,0],[hi,length],[lo,length]])))
    return s
def mapping(key,h,w=10.5,l=40):
    return projection(w,l)@h if key=="M" else TO_EN@S@T@h
def refpoints(key,t):
    ref=json.loads((out/"reference.json").read_text())
    p=np.array(ref[key][str(t)],float).reshape(-1,2)
    if key=="M":return (p-[0,ref["offset_y"].get(str(t),0)])/2+[2640,500]
    return p/.3+[2240,0]
def data(key):
    return {f:(np.array(h),n,e,pd.DataFrame(rows,columns=["track_id","class_name","x","y"]),np.array(d).reshape(-1,2)) for f,h,n,e,rows,d in map(json.loads,(out/(key+".jsonl")).read_text().splitlines())}

