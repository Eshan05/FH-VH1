from pathlib import Path
import cv2,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
repo=root.parents[1]
import sys
scene=sys.argv[1]
d=pd.read_csv(repo/f'artifacts/pybench/trt{scene}120/tracks.csv')
d=d[d.class_name.isin(['car','van','truck','bus','tricycle'])]
marks=[]
for i,g in d.groupby('track_id'):
    if g.class_name.nunique()>1 and len(g)>=5:
        marks.append(g.iloc[len(g)//2])
cap=cv2.VideoCapture(str(repo/f'artifacts/originals/{scene}_Merged.MP4'))
cap.set(1,int(d.source_frame.min()))
imgs=[]
for f,g in pd.DataFrame(marks).groupby('source_frame'):
    while cap.get(1)<f:assert cap.grab()
    ok,im=cap.read()
    assert ok
    for p in g.itertuples():
        w=int(max(p.x2-p.x1,p.y2-p.y1)*1.25)
        patch=cv2.resize(cv2.getRectSubPix(im,(w,w),(p.center_x,p.center_y)),(164,164))
        cv2.putText(patch,str(p.track_id),(4,21),0,.65,(0,240,255),2,16)
        imgs.append(patch)
cap.release()
imgs+=[np.zeros_like(imgs[0])]*(-len(imgs)%6)
cv2.imwrite(str(root/f'class-flow/{scene}.jpg'),np.vstack([np.hstack(imgs[i:i+6]) for i in range(0,len(imgs),6)]))
