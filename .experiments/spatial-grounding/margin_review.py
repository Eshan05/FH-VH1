from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
out=root/'margin-flow'
marks={
 10400:{'beyond-edge':[(949,289),(1139,152)],'median-side':[(1012,144),(1093,94),(416,529),(221,580),(264,621)],'outer-side':[(1050,101),(67,642)]},
 10640:{'beyond-edge':[(949,289),(1139,152)],'median-side':[(839,245),(1132,68),(339,571),(260,609)],'outer-side':[(908,183),(275,518)]}}
idx=['source_frame','track_id']
data=pd.read_csv(out/'tracks.csv').merge(pd.read_csv(root.parents[1]/'artifacts/l3/approach30/kinematics.csv')[idx+['center_x','center_y']],on=idx,validate='1:1')
rows=[]
for f,types in marks.items():
    g=data[data.source_frame==f]
    for label,pts in types.items():
        for x,y in pts:
            d=np.hypot(g.center_x/3-x,g.center_y/3-y)
            p=g.loc[d.idxmin()]
            rows.append([f,x,y,label,p.position if d.min()<13 else 'unmatched',p.link,p.track_id,round(d.min(),1)])
audit=pd.DataFrame(rows,columns=['frame','x','y','expected','actual','link','id','distance'])
print(audit.to_string(index=False))
audit.to_csv(out/'positions.csv',index=False)
print(data[data.position.eq('beyond-edge')].groupby('track_id').size().nlargest(8))
