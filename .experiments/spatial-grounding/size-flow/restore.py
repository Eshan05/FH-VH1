"""Recover only exact-centre matches from archived original-scale proposals."""
from pathlib import Path
import json,numpy as np,pandas as pd
out=Path(__file__).resolve().parent
root=out.parent
tracks=pd.read_csv(root/'class-flow/tracks.csv')
riders=tracks[tracks.class_name=='motorcycle']
rows=[]
def match(f,boxes):
    if not boxes:return
    xy=np.array(boxes)
    centers=(xy[:,:2]+xy[:,2:])/2
    for p in riders[riders.source_frame==f].itertuples():
        found=np.flatnonzero(np.linalg.norm(centers-[p.center_x,p.center_y],axis=1)<.01)
        if len(found)==1:rows.append([p.track_id,f,*xy[found[0]]])
for file in (root.parent/'tracking/merge/Intersection330').glob('*.json'):
    d=json.loads(file.read_text())
    match(d['source'],[np.array(b)+[x,y,x,y] for x,y,boxes,scores,labels in d['raw'] for b,c in zip(boxes,labels) if c==3])
for file in (root/'small').glob('[0-9]*.json'):
    match(int(file.stem),[box for _,s,c,q,*box in json.loads(file.read_text()) if s==1280 and c=='motorcycle' and q>.15])
d=pd.DataFrame(rows,columns=['track_id','source_frame','x1','y1','x2','y2'])
assert not d.duplicated(['track_id','source_frame']).any()
print(len(d),d.track_id.nunique())
d.to_csv(out/'restored.csv',index=False)
