from pathlib import Path
import sys,json
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
from bus_layer import families
out=root/'bus-flow'
a=pd.read_csv(root/'rider-flow/tracks.csv')
b=pd.read_csv(out/'tracks.csv')
ids=[80,82,278]
x=a[a.track_id.isin(ids)]
y=b[b.track_id.isin(ids)]
assert y.track_id.nunique()==1 and y.source_frame.is_unique
assert set(x.source_frame)==set(y.source_frame)
assert y.lane.eq('outer').all()
keys=['source_frame','track_id']
def control(d):
    return d[~d.track_id.isin(ids)].set_index(keys).sort_index().drop(columns='queue_candidate')
pd.testing.assert_frame_equal(control(a),control(b))
assert (out/'routes.csv').read_bytes()==(root/'rider-flow/routes.csv').read_bytes()
for label,g in [('before',x),('after',y)]:
    print(label,len(g),g.lane.count(),g.queue_candidate.sum(),g[g.queue_candidate].source_frame.duplicated().sum())
print('other queue flag changes',sum(a.set_index(keys).loc[control(a).index,'queue_candidate']!=b.set_index(keys).loc[control(b).index,'queue_candidate']))
# Control cases: close parallel buses, brief overlap, different trajectories,
# stationarity, plus a pair of overlapping fragments moving together.
def track(i,offset,speed=8,n=20):
    x=offset+np.arange(n)*speed
    return pd.DataFrame(dict(source_frame=np.arange(n)*6,track_id=i,class_name='bus',x=x,y=10,x1=x-110,x2=x+110,y1=0,y2=130))
for other in [track(2,140),track(2,10,n=5),track(2,100,-8),track(2,20,0)]:
    assert not families(pd.concat([track(1,0),other]))
assert families(pd.concat([track(1,0),track(2,40)]))==[[1,2]]
# Inspect independent saved tracker replays for unintended matches.
for clip in ['Intersection120','Multi_Road120','Intersection330']:
    rows=json.loads((root.parent/'tracking/merge'/(clip+'.json')).read_text())['base']
    d=pd.DataFrame(rows,columns=['source_frame','track_id','class_name','x1','y1','x2','y2'])
    d['class_name']=np.where(d.class_name==4,'bus','other')
    d['x']=(d.x1+d.x2)*.375/2
    d['y']=(d.y1+d.y2)*.375/2
    print(clip,'bus IDs',d[d.class_name=='bus'].track_id.nunique(),'families',families(d))
