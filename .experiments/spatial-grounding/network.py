"""FH-VH1: scene-local road geometry. Run from the repo's pybench environment."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import cv2
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
from video_intelligence import l2
src=repo/'artifacts/l3/approach30'
k=pd.read_csv(src/'kinematics.csv')
k=k[k.kinematics_valid & ~k.class_name.isin(['person','bicycle'])].copy()
mat={int(a[0]):a[1:].reshape(3,3) for a in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mat[9890]=np.eye(3)
for f,g in k.groupby('source_frame'):
    xy=cv2.perspectiveTransform(g[['center_x','center_y']].to_numpy()[None],mat[f])[0]
    k.loc[g.index,['x','y']]=xy*.375

# Opposite sides of the junction, ordered by increasing image x.
arms={'SE':np.array([[16,802],[165,731],[327,647],[480,562],[563,518]]),
      'NW':np.array([[866,349],[963,288],[1050,238],[1128,190],[1203,148],[1300,94],[1380,47],[1438,13]])}
k['arm']=''
for arm,p in arms.items():
    mask=k.x.between(p[0,0],p[-1,0])
    k.loc[mask,'arm']=arm
    k.loc[mask,'delta']=k.y[mask]-np.interp(k.x[mask],*p.T)
k['dir']=np.where(k.delta>0,'E','W')
k['dist']=k.delta.abs()
# One vote per moving track and arm. Exclude first 6 seconds from fitting.
train=k[(k.source_frame>=10070)&k.class_name.isin(['car','van','truck'])&k.speed_kmh.gt(3)&k.dist.between(5,98)]
for key,g in train.groupby(['arm','dir']):
    print(key,g.groupby('track_id').dist.median().round().sort_values().tolist())
cfg=l2.ProjectionConfig()
ts=l2.parse_telemetry(repo/'artifacts/l3/verified/intersection.srt',cfg)
pose=ts.iloc[(ts.time_seconds-329.996).abs().argmin()]
def ground(p):
    df=pd.DataFrame(np.asarray(p)/.375,columns=['bottom_x','bottom_y'])
    return l2.project_ground_points(df,cfg,pose)[['ground_east_m_raw','ground_north_m_raw']].to_numpy()
def geographic(p):
    return (np.degrees(p/l2.EARTH_RADIUS_M/[np.cos(np.radians(pose.latitude)),1])+[pose.longitude,pose.latitude]).tolist()
# Dashed line observed in reference frame. The other links lack reliable lane splits.
paint=np.array([[1100,245],[1181,194],[1275,138],[1353,87]])
links={}
for arm,line in arms.items():
    for dr,sign in [('E',1),('W',-1)]:
        key=arm+'-'+dr
        width={'NW-E':67,'NW-W':81,'SE-E':79,'SE-W':100}[key]
        corridor=np.vstack([line,line[::-1]+[0,sign*width]])
        links[key]=corridor
        mask=(k.arm==arm)&(k.dir==dr)&k.dist.between(4,width)
        k.loc[mask,'link']=key
k['lane']=''
k['motion']='unknown'
k['track_side']=''
for i,g in k.groupby('track_id'):
    g=g.sort_values('source_frame')
    # Do not infer heading from jitter in stationary detections or across missing frames.
    for _,b in g.groupby(g.source_frame.diff().ne(6).cumsum()):
        dx=b.x.shift(-3)-b.x.shift(3)
        dy=b.y.shift(-3)-b.y.shift(3)
        valid=(abs(dx)>6)&(abs(dy+.56*dx)<abs(dx)*.75)
        for dr,mask in [('E',valid&(dx<0)),('W',valid&(dx>0))]:
            k.loc[b.index[mask],'motion']=dr
k['link']=k.link.fillna('')
bad=(k.motion!='unknown')&(k.motion!=k.dir)
k.loc[bad,'link']=''
z=k.y-np.interp(k.x,*paint.T)
inpaint=(k.link=='NW-E')&k.x.between(paint[0,0],paint[-1,0])
k.loc[inpaint&(z < -4),'lane']='median'
k.loc[inpaint&(z > 4),'lane']='outer'
# Coordinates are the stabilized image-centre proxy, not a recovered tyre contact.
k[['east','north']]=ground(k[['x','y']])
k[['lon','lat']]=np.array(geographic(k[['east','north']].to_numpy()))
k['osm_way']=k.link.str[-1].map({'W':250162145,'E':239844585}).astype('Int64')
k.loc[k.link=='','dir']=''
k['approach']=k.link.str[:2]
k['flow']=k.link.map({'NW-E':'in','SE-W':'in','NW-W':'out','SE-E':'out'}).fillna('')
cols='source_frame track_id class_name link approach flow dir motion lane speed_kmh lon lat osm_way'.split()
k[cols].to_csv(root/'bindings.csv',index=False)
features=[]
def add(kind,name,p,**attrs):
    coords=geographic(ground(p))
    if kind=='Polygon':coords=[coords+[coords[0]]]
    features.append(dict(type='Feature',properties=dict(name=name,**attrs),geometry=dict(type=kind,coordinates=coords)))
for key,line in links.items():add('Polygon',key,line,role='approximate corridor')
for key,line in arms.items():add('LineString',key,line,role='median')
add('LineString','NW-E',paint,role='lane separator')
for i,g in k.groupby('track_id'):
    g=g.sort_values('source_frame')
    for _,b in g.groupby(g.source_frame.diff().ne(6).cumsum()):
        if len(b)<6:continue
        a=b[b.link!='']
        if len(a)<6:continue
        first,last=a.link.iloc[0],a.link.iloc[-1]
        if first==last or a.flow.iloc[0]!='in' or a.flow.iloc[-1]!='out':continue
        if (a.link==first).sum()<3 or (a.link==last).sum()<3:continue
        add('LineString',str(i),b[['x','y']],role='observed through path',origin=first,destination=last)
(root/'network.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),allow_nan=False))
metrics=k[k.lane!=''].groupby(['source_frame','lane']).agg(observations=('track_id','size'),median_kmh=('speed_kmh','median'))
metrics.to_csv(root/'lane-metrics.csv')
print('through paths',len(features)-7,'bound',k.link.ne('').sum(),'of',len(k),'lane',k.lane.ne('').sum())
# Visual picks made on raw_10040.jpg. Match by proximity only, not predicted lane.
g=k[k.source_frame==10040]
for lane,points in [('median',[(340,570),(570,401),(700,310),(857,219)]),('outer',[(440,565),(552,488),(625,420),(917,247),(980,208),(1060,155)])]:
    for x,y in points:
        dist=np.hypot((g.center_x-2400)*.8-x,g.center_y*.8-y)
        r=g.loc[dist.idxmin()]
        print(x,y,lane,round(dist.min()),r.track_id,r.lane if dist.min()<28 else 'miss')
