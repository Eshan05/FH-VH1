from pathlib import Path
import cv2,pandas as pd,numpy as np
root=Path(__file__).resolve().parent
out=root/'class-flow'
out.mkdir(exist_ok=True)
d=pd.read_csv(root/'bus-flow/tracks.csv')
idx=['track_id','source_frame']
l3=pd.read_csv(root.parents[1]/'artifacts/l3/approach30/kinematics.csv')
d=d[d.groupby('track_id').class_name.transform('nunique')>1].merge(l3[idx+['x1','x2','y1','y2','confidence']],on=idx).sort_values(idx)
d.to_csv(out/'changing.csv',index=False)
cap=cv2.VideoCapture(str(root.parents[1]/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,9890)
views={}
for f,g in d.groupby('source_frame'):
    while cap.get(1)<f:assert cap.grab()
    ok,im=cap.read()
    assert ok
    for r in g.itertuples():
        w=int(max(r.x2-r.x1,r.y2-r.y1)*1.15)
        patch=cv2.getRectSubPix(im,(w,w),(r.center_x,r.center_y))
        views[r.track_id,f]=cv2.resize(patch,(126,126))
rows=[]
for i,g in d.groupby('track_id'):
    row=np.hstack([views[i,p.source_frame] for p in g.iloc[np.linspace(0,len(g)-1,5).astype(int)].itertuples()])
    cv2.putText(row,str(i),(4,22),0,.68,(0,220,255),2,16)
    rows.append(row)
cap.release()
cv2.imwrite(str(out/'views.jpg'),np.hstack([np.vstack(rows[:10]),np.vstack(rows[10:]+[np.zeros_like(rows[0])])]))
