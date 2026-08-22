from pathlib import Path
import sys,cv2,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path[:0]=[str(repo),str(repo/'.experiments/ednet-tensorrt-cpp/python-packages')]
from video_intelligence import l1
net=l1.RoadUserDetector('ednet-trt',str(repo/'.experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine'),'0',1280,.15,.5,800,False)
polys=l1.load_roi_polygons(str(repo/'configs/l1_rois.json'),'Intersection_Merged.MP4',3840,2160)
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,10580)
rows=[]
for i in range(25):
    if i:
        for _ in range(5):assert cap.grab()
    ok,im=cap.read()
    assert ok
    x,y=np.interp(i,[0,12,24],[766,846,934])*3,np.interp(i,[0,12,24],[481,540,617])*3
    d=net._infer(im[880:,2048:3328])
    boxes=d.boxes+np.float32([2048,880,2048,880])
    for box,c,q in zip(boxes,d.classes,d.scores):
        a,b,u,v=map(float,box)
        cx,cy=(a+u)/2,(b+v)/2
        if np.hypot(cx-x,cy-y)>75:continue
        gap=max(cv2.pointPolygonTest(p,(cx,v),True) for p in polys)
        rows.append([10580+6*i,net.names[int(c)],q,a,b,u,v,gap])
cap.release()
p=pd.DataFrame(rows,columns=['frame','class','confidence','x1','y1','x2','y2','signed_px'])
p.to_csv(root/'bus-flow/south.csv',index=False)
print(p.frame.nunique(),p['class'].value_counts(),p.signed_px.describe())
