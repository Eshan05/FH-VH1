import cv2,numpy as np,pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parent
repo=root.parents[2]
d=pd.read_csv(repo/'artifacts/l3/approach30/kinematics.csv')
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
marks=[]
for c in ['bicycle','tricycle','bus','truck']:
    for tid,g in d[d.class_name==c].groupby('track_id'):
        marks.append(g.iloc[len(g)//2])
imgs={}
cap.set(1,9890)
for f,g in pd.DataFrame(marks).groupby('source_frame'):
    while cap.get(1)<f:assert cap.grab()
    ok,im=cap.read()
    assert ok
    for p in g.itertuples():
        w=max(100,int(1.45*max(p.x2-p.x1,p.y2-p.y1)))
        a=cv2.resize(cv2.getRectSubPix(im,(w,w),(p.center_x,p.center_y)),(164,164))
        cv2.rectangle(a,(0,0),(164,20),(0,0,0),-1)
        cv2.putText(a,f'{p.class_name} {p.track_id}',(3,16),0,.52,(255,255,255),1,16)
        imgs[p.track_id]=a
cap.release()
a=[imgs[p.track_id] for p in marks]
a+=[np.zeros_like(a[0])]*(-len(a)%6)
cv2.imwrite(str(root/'rare.jpg'),np.vstack([np.hstack(a[i:i+6]) for i in range(0,len(a),6)]))
