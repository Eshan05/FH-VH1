from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
out=root/'rider-flow'
base=root/'margin-flow'
old=pd.read_csv(base/'tracks.csv')
new=pd.read_csv(out/'tracks.csv')
idx=['source_frame','track_id']
xy=pd.read_csv(root.parents[1]/'artifacts/l3/approach30/kinematics.csv')[idx+['center_x','center_y']]
pd.testing.assert_frame_equal(old[old.class_name!='motorcycle'].reset_index(drop=True),
    new.loc[new.class_name!='motorcycle',old.columns].reset_index(drop=True))
assert (base/'slow-groups.csv').read_bytes()==(out/'slow-groups.csv').read_bytes()
old=old.merge(xy,on=idx,validate='1:1')
# Reviewed sequential crops at x=690 in gate-review.jpg. Index relative to each window.
truth={9890:[('W',4),('W',9),('W',16),('W',18)],
       10040:[('W',4),('W',8),('W',14),('W',20)],
       10190:[('W',8),('W',13),('E',20)],
       10340:[('E',1),('E',7),('W',11),('E',12),('W',20)],
       10490:[('E',10),('E',19),('W',21)],
       10640:[('E',2),('E',8)]}
def events(data):
    events=[]
    for tid,g in data.sort_values('source_frame').groupby('track_id'):
        for p,q in zip(g.itertuples(),g.iloc[1:].itertuples()):
            if q.source_frame-p.source_frame>18:continue
            if (p.center_x<690)==(q.center_x<690):continue
            ratio=(690-p.center_x)/(q.center_x-p.center_x)
            if p.center_y+ratio*(q.center_y-p.center_y)<1400:continue
            frame=p.source_frame+ratio*(q.source_frame-p.source_frame)
            direction='W' if q.center_x>p.center_x else 'E'
            events.append([frame,tid,direction,q.link,q.route,q.source_frame-p.source_frame])
    return pd.DataFrame(events,columns=['frame','track','direction','link','route','step']).sort_values('frame')
marks=pd.read_csv(base/'positions.csv')
rows=[]
for name,data in [('before',old),('after',new)]:
    d=data[data.class_name=='motorcycle']
    routes=pd.read_csv((base if name=='before' else out)/'routes.csv')
    assert not routes.track_id.duplicated().any()
    print(name,len(d),'motorcycle samples;',d.track_id.nunique(),'IDs;',d.link.notna().sum(),'linked;',len(routes),'all routes')
    print(routes[routes.track_id.isin(d.track_id)].route.value_counts().to_dict())
    e=events(d)
    e.to_csv(out/(name+'-gate.csv'),index=False)
    print('30s gate',e.direction.value_counts().to_dict())
    for start,refs in truth.items():
        window=e[(e.frame>=start)&(e.frame<start+150)]
        claimed=set()
        for direction,i in refs:
            delta=((window.frame-start)/6-i).abs()
            ok=window[(window.direction==direction)&(delta<=1.5)&~window.index.isin(claimed)]
            if len(ok):claimed.add(delta.loc[ok.index].idxmin())
        print(start,'matched',len(claimed),'of',len(refs),'extra',len(window)-len(claimed))
        print(window.round(1).to_string(index=False))
    for p in marks[marks.actual=='unmatched'].itertuples():
        g=d[d.source_frame==p.frame]
        dist=np.hypot(g.center_x/3-p.x,g.center_y/3-p.y)
        hit=g.loc[dist.idxmin()] if len(g) and dist.min()<13 else None
        rows.append([name,p.frame,p.x,p.y,p.expected,*([hit.track_id,hit.link,hit.position] if hit is not None else [None]*3)])
audit=pd.DataFrame(rows,columns=['run','frame','x','y','expected','track','link','position'])
audit.to_csv(out/'misses.csv',index=False)
print(audit.tail().to_string(index=False))
