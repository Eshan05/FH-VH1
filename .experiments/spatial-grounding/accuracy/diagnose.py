from score import run,root,picks,cut,names,pairs,iou
from junction_boxes import collapse
from junction_transfer import alignment
from approach_views import S,T,transform
from reference import offset
from collect import clips
import pandas as pd,numpy as np
mats=alignment(run)
rows=[]
for start,f,r,gt in picks():
    if start==5700:continue
    boxes=np.asarray([p[2] for p in gt])
    a=np.load(run/f'{f}.npy')
    raw=cut(a,r)
    d=cut(collapse(a)[0],r)
    clip=next(c for c,frames in clips.items() if f in frames)
    tr=pd.read_csv(run/f'input-{clip}.csv')
    tr=tr[tr.source_frame==f].reset_index(drop=True)
    xy=transform(np.linalg.inv(S@T@mats[f]),tr[['x','y']].values)/2-offset(r)
    delta=np.linalg.norm(xy[None,:,:]-(boxes[:,:2]+boxes[:,2:])[:,None]/2,axis=-1)
    limit=np.minimum(12,(boxes[:,2]-boxes[:,0])*.45)
    assigned=dict(pairs(np.maximum(1-delta/(2*limit[:,None]),0)))
    for mode,pred in [('raw',raw),('collapsed',d)]:
        sim=iou(boxes,pred[:,:4])
        ref=np.array([v[1] for v in gt])
        result=np.array([names[int(v)] for v in pred[:,5]])
        matches=pairs(sim*(ref[:,None]==result[None,:]))
        for cls in set(ref)|set(result):
            rows.append([mode,cls,np.count_nonzero(ref==cls),np.count_nonzero(result==cls),sum(ref[i]==cls for i,_ in matches)])
    for i,(_,cls,_,_) in enumerate(gt):
        rows.append(['centre',cls,1,0,int(i in assigned)])
summary=pd.DataFrame(rows,columns='mode cls truth predictions hit'.split()).groupby(['mode','cls']).sum()
print(summary)
summary.to_csv(root/'diagnosis.csv')
