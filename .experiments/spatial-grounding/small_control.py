from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd().parents[1]))
from video_intelligence import l1
import cv2,numpy as np,pandas as pd
names=l1.EDNET_CANONICAL_NAMES
ids={v:k for k,v in names.items()}
rows=[]
for start in (10340,10580):
    tracker=l1.make_tracker('fasttrack',.35,.15,30,'0')
    for f in range(start,start+150,6):
        data=json.loads(Path(f'small/{f}.json').read_text())
        a=np.array([[x,y,u,v,q,ids[c]] for _,size,c,q,x,y,u,v in data if size==1280 and q>.15],dtype=np.float32)
        a[:,[1,3]]-=880
        d=l1.DetectionSet(a[:,:4],a[:,4],a[:,5].astype(np.int32))
        im=cv2.copyMakeBorder(cv2.imread(f'small/{f}.jpg'),320,0,0,0,cv2.BORDER_CONSTANT)
        for t in l1.update_tracker(tracker,d,im,names):
            if names[t.class_id]=='motorcycle':rows.append([f,t.track_id,(t.x1+t.x2)/2,(t.y1+t.y2)/2+880])
df=pd.DataFrame(rows,columns=['frame','id','x','y'])
df.to_csv('small/control.csv',index=False)
marks=pd.read_csv('margin-flow/positions.csv')
for p in marks[marks.actual=='unmatched'].itertuples():
    b=df[df.frame==p.frame]
    print(p.frame,p.x,round(np.hypot(b.x/3-p.x,b.y/3-p.y).min(),1))
