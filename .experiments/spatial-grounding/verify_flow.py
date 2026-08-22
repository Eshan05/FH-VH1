from pathlib import Path
import json
import cv2
import pandas as pd
from collections import Counter
import sys
out=Path(__file__).resolve().parent/('margin-flow' if '--margin' in sys.argv else 'paint-flow' if '--paint' in sys.argv else 'flow')
if '--riders' in sys.argv:out=out.parent/'rider-flow'
if '--bus' in sys.argv:out=out.parent/'bus-flow'
if '--classes' in sys.argv:out=out.parent/'class-flow'
data=pd.read_csv(out/'tracks.csv')
features=json.loads((out/'traffic.geojson').read_text())['features']
print(Counter(f['properties']['role'] for f in features))
for feat in features:
    geom=feat['geometry']
    xy=geom['coordinates']
    if geom['type']=='Polygon':
        xy=xy[0]
        assert xy[0]==xy[-1]
    assert all(73.76<x<73.78 and 18.56<y<18.58 for x,y in xy)
assert data.source_frame.nunique()==150
assert not data.duplicated(['source_frame','track_id']).any()
assert data[data.lane.notna()].link.eq('NW-E').all()
import numpy as np
for feat in features:
    if feat['properties']['role']!='estimated lane':continue
    name=feat['properties']['lane']
    origin=np.array([73.77,18.56])
    ring=((np.array(feat['geometry']['coordinates'][0])-origin)*1e5).astype('float32')
    points=(data.loc[data.lane==name,['lon','lat']].to_numpy()-origin)*1e5
    outside=sum(cv2.pointPolygonTest(ring,tuple(p),False)<0 for p in points)
    print(name,len(points),'outside polygon',outside)
    assert outside==0
assert data[data.state=='branch'].travel.notna().all()
for q in pd.read_csv(out/'slow-groups.csv').itertuples():
    ids=list(map(int,q.ids.split()))
    assert len(set(ids))==len(ids)>=2
    for i in ids:
        group=data[(data.track_id==i)&data.source_frame.between(q.frame-30,q.frame)]
        assert len(group)==6 and group.speed_kmh.le(5).all()
        assert group.iloc[-1].lane==q.lane
print('Assigned',data.link.notna().sum(), 'junction',data.state.eq('junction').sum())
ref=pd.read_csv(out.parent/'links.csv')
if '--bus' in sys.argv or '--classes' in sys.argv:
    merged=pd.read_csv(out/'merged.csv')
    aliases={(p.source_frame,int(i)):p.track_id for p in merged.itertuples() for i in p.members.split()}
    ref['id']=[aliases.get((r.frame,r.id),r.id) for r in ref.itertuples()]
check=ref.merge(data,left_on=['frame','id'],right_on=['source_frame','track_id'],validate='1:1')
print('Correct, unresolved, total',sum(check.expected==check.direction),check.direction.isna().sum(),len(check))
assert len(check)==197
assert check.expected.eq(check.direction).all()
cap=cv2.VideoCapture(str(out/'network.mp4'))
n=0
while True:
    ok,image=cap.read()
    if not ok:break
    assert image.shape==(972,2040,3) and image.std()>15
    n+=1
assert n==50
print('Video OK')
