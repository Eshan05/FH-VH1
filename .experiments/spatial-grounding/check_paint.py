from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
raw=pd.read_csv(root.parents[1]/'artifacts/l3/approach30/kinematics.csv')
raw=raw[raw.kinematics_valid & raw.class_name.isin(['car','van','truck','bus'])]
rows=[]
for frame,labels in json.loads((root/'lane_checks.json').read_text()).items():
    group=raw[raw.source_frame==int(frame)]
    used=set()
    for label,points in labels.items():
        for x,y in points:
            dist=np.hypot((group.center_x-2400)*.8-x,group.center_y*.8-y)
            i=dist.idxmin()
            tid=int(group.loc[i,'track_id']) if dist[i]<=28 else None
            if tid is not None:
                assert tid not in used
                used.add(tid)
            rows.append((int(frame),x,y,label,tid,round(dist[i],2)))
audit=pd.DataFrame(rows,columns=['source_frame','x','y','expected','track_id','distance'])
print('matched',audit.track_id.count(),len(audit))
for name in ['flow','paint-flow','margin-flow']:
    data=pd.read_csv(root/name/'tracks.csv').sort_values(['track_id','source_frame'])
    idx=['source_frame','track_id']
    audit=audit.merge(data[idx+['lane']].rename(columns={'lane':name}),on=idx,how='left',validate='m:1')
    status=np.where(audit[name].isna(),'unknown',np.where(audit.expected==audit[name],'correct','wrong'))
    prev=data.shift()
    flips=(data.track_id.eq(prev.track_id)&data.source_frame.sub(prev.source_frame).eq(6)&data.lane.notna()&prev.lane.notna()&data.lane.ne(prev.lane))
    print(name,data.lane.count(),'assigned,',flips.sum(),'direct switches')
    print(pd.crosstab(audit.source_frame,status,margins=True))
    print(audit[status=='wrong'].to_string(index=False))
audit.to_csv(root/'margin-flow/checks.csv',index=False)
print(pd.crosstab(data.link,data.position))
print(audit[audit['paint-flow'].notna()&audit['margin-flow'].isna()].to_string(index=False))
