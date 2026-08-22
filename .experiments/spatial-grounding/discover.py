"""Offline road-network discovery from stabilised motion; no geometry from network.py."""
from pathlib import Path
import sys,json
import cv2
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
from video_intelligence import l2
src=repo/'artifacts/l3/approach30'
cfg=l2.ProjectionConfig()
ts=l2.parse_telemetry(repo/'artifacts/l3/verified/intersection.srt',cfg)
pose=ts.iloc[(ts.time_seconds-329.996).abs().argmin()]
def ground(p):
    df=pd.DataFrame(np.asarray(p)/.375,columns=['bottom_x','bottom_y'])
    return l2.project_ground_points(df,cfg,pose)[['ground_east_m_raw','ground_north_m_raw']].to_numpy()
def geographic(p):
    return (np.degrees(p/l2.EARTH_RADIUS_M/[np.cos(np.radians(pose.latitude)),1])+[pose.longitude,pose.latitude]).tolist()
k=pd.read_csv(src/'kinematics.csv')
k=k[k.kinematics_valid & ~k.class_name.isin(['person','bicycle'])].copy().sort_values(['track_id','source_frame'])
mat={int(a[0]):a[1:].reshape(3,3) for a in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mat[9890]=np.eye(3)
for f,g in k.groupby('source_frame'):
    xy=cv2.perspectiveTransform(g[['center_x','center_y']].to_numpy()[None],mat[f])[0]
    k.loc[g.index,['x','y']]=xy*.375
k['part']=(k.track_id.ne(k.track_id.shift())|k.source_frame.diff().gt(12)).cumsum()
groups=k.groupby('part')
# Dominant motion axis estimated from long uninterrupted displacements.
d=(groups[['x','y']].last()-groups[['x','y']].first()).to_numpy()
long=d[np.linalg.norm(d,axis=1)>450]
theta=np.median(np.arctan2(long[:,1]*np.sign(long[:,0]),abs(long[:,0])))
R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
k[['s','t']]=k[['x','y']].to_numpy()@R
for v in ['s','t']:
    k['d'+v]=groups[v].shift(-3)-groups[v].shift(3)
straight=k[(k.ds.abs()>10)&(k.dt.abs()<.4*k.ds.abs())]
mid=np.mean([a.groupby('part').t.median().median() for _,a in straight.groupby(straight.ds>0)])
k.t-=mid
cross=k[(k.dt.abs()>10)&(k.ds.abs()<k.dt.abs())]
s0=cross.groupby('part').s.median().median()
k.s-=s0
def pixel(st):
    return (np.asarray(st)+[s0,mid])@R.T
# Learn opposing streams in cross-sections. One vote per track per section.
gx=np.arange(-750,801,50)
use=k[(k.t.abs()<90)&(k.ds.abs()>7)&(k.dt.abs()<.55*k.ds.abs())]
def profile(sign):
    pts=[]
    for s in gx:
        h=use[((use.s-s).abs()<100)&(sign*use.ds>0)&(sign*use.t<0)]
        v=h.groupby('track_id').t.median()
        pts.append([*np.percentile(v,[25,75]),len(v)] if len(v)>=3 else [np.nan,np.nan,len(v)])
    a=pd.DataFrame(pts)
    a[[0,1]]=a[[0,1]].interpolate(limit_direction='both').rolling(3,center=True,min_periods=1).mean()
    return a.to_numpy()
e,w=profile(-1),profile(1)
divider=(e[:,0]+w[:,1])/2
split=e[:,:2].mean(1)
lo,hi=370,668
class_mode='--classes' in sys.argv
bus_mode=class_mode or '--bus' in sys.argv
riders=bus_mode or '--riders' in sys.argv
margin=riders or '--margin' in sys.argv
refined=margin or '--paint' in sys.argv
if refined:
    from paint import refine
    split,lo,hi=refine(root,repo,mat,pixel,gx,split)
edges={'E':e[:,1]+17,'W':w[:,0]-17}
out=root/('rider-flow' if riders else 'margin-flow' if margin else 'paint-flow' if refined else 'flow')
if bus_mode:
    from bus_layer import consolidate
    out=root/('class-flow' if class_mode else 'bus-flow')
    k=consolidate(k,out,repo,pose,cfg,mat,R,s0,mid)
if riders:
    from rider_layer import replace_riders
    k=replace_riders(k,out,mat,R,s0,mid)
if class_mode:
    from track_classes import apply_classes
    apply_classes(k,src,out)
def sample(v):return np.interp(k.s,gx,v)
k['link']=''
k['lane']=''
k['direction']=''
k['state']='outside'
for d,sign in [('E',1),('W',-1)]:
    m=((k.t-sample(divider))*sign>3)&((sample(edges[d])-k.t)*sign>0)&k.s.between(gx.min(),gx.max())
    m &= ~((k.ds*sign>5)&(k.dt.abs()<k.ds.abs()))
    for side,u in [('NW',k.s>155),('SE',k.s< -155)]:
        k.loc[m&u,'link']=side+'-'+d
    k.loc[m & k.link.ne(''),'direction']=d
k.loc[k.link!='','state']='corridor'
# Keep lane splits only where the image has independently visible paint.
lane=(k.link=='NW-E')&k.s.between(lo,hi)
k.loc[lane & (k.t<sample(split)-4),'lane']='median'
k.loc[lane & (k.t>sample(split)+4),'lane']='outer'
if margin:
    from margin import find_edge
    curb=find_edge(root,gx,split,divider)
    k['position']=''
    for link in ['SE-E','SE-W','NW-W']:
        half=(sample(edges[link[-1]])+sample(divider))/2
        offset=(k.t-half)*(1 if link.endswith('E') else -1)
        sel=k.link.eq(link)&k.s.abs().between(220,700)
        k.loc[sel&(offset<-5),'position']='median-side'
        k.loc[sel&(offset>5),'position']='outer-side'
    delta=k.t-sample(curb)
    k.loc[lane & (delta>=-3),'lane']=''
    k.loc[lane & (delta.abs()<=3),'position']='edge'
    roadside=k.s.between(lo,hi)&(delta>3)&(delta<=sample(curb-split))
    k.loc[roadside,'position']='beyond-edge'
    k.loc[k.lane!='','position']=k.lane
k.loc[(k.s.abs()<=155)&(k.t.abs()<95),'state']='junction'
# Branch gates are defined relative to the detected axis and crossing centre.
# The northern side is sparse: retain single-track paths as low support.
for name,mask in [('south',k.t.between(95,205)&k.s.between(-115,105)),('north',k.t.between(-235,-95)&k.s.between(-260,5))]:
    k.loc[mask,'link']=name
    k.loc[mask,'state']='branch'
k[['east','north']]=ground(k[['x','y']])
k[['lon','lat']]=geographic(k[['east','north']].to_numpy())
k['route']=''
paths=[]
for part,b in k.groupby('part'):
    if len(b)<10:continue
    a=b[b.link!='']
    if not len(a):continue
    # Reject isolated boundary hits, reversed or disconnected paths.
    runs=[(g.link.iloc[0],g) for _,g in b.groupby(b.link.ne(b.link.shift()).cumsum()) if len(g)>=3 and g.link.iloc[0]]
    if len(runs)<2:continue
    origin,first=runs[0]
    dest,last=runs[-1]
    if origin==dest or origin in ['NW-W','SE-E'] or dest in ['NW-E','SE-W']:continue
    g=b.loc[(b.source_frame>=first.source_frame.min())&(b.source_frame<=last.source_frame.max())]
    if not (g.state=='junction').any():continue
    xy=g[['x','y']].to_numpy()
    if np.linalg.norm(xy[-1]-xy[0])<150 or np.linalg.norm(np.diff(xy,axis=0),axis=1).max()>110:continue
    route=origin+' > '+dest
    k.loc[g.index,'route']=route
    for branch,z,dr in [(origin,first,'in'),(dest,last,'out')]:
        if branch in ('north','south'):k.loc[z.index,'direction']=dr
    paths.append((route,int(g.track_id.iloc[0]),xy))
k['travel']=''
k.loc[k.link.isin(['NW-E','SE-W'])|(k.direction=='in'),'travel']='in'
k.loc[k.link.isin(['NW-W','SE-E'])|(k.direction=='out'),'travel']='out'
# Slow platoon proxy. Exclude permanently static objects and flag crop censoring.
k['slow']=False
eligible_type=k.queue_type if class_mode else k.class_name.isin(['car','van','bus','truck'])
cars=k[eligible_type & k.link.eq('NW-E')].copy()
cars['range']=cars.groupby('part').s.transform('max')-cars.groupby('part').s.transform('min')
cars['eligible']=(cars['range']>35)&(cars.speed_kmh<=5)
reset=(cars.part!=cars.part.shift())|cars.source_frame.diff().ne(6)|~cars.eligible
cars['slow']=cars.eligible & (cars.eligible.groupby(reset.cumsum()).cumsum()>=6)
k.loc[cars.index,'slow']=cars.slow
queues=[]
for (f,l),b in cars[cars.lane!=''].groupby(['source_frame','lane']):
    run=[]
    def finish():
        if len(run)<2:return
        lo,hi=run[0].s,run[-1].s
        ss=np.linspace(lo,hi,20)
        center=(divider+split)/2 if l=='median' else (edges['E']+split)/2
        xy=pixel(np.column_stack([ss,np.interp(ss,gx,center)]))
        length=np.linalg.norm(np.diff(ground(xy),axis=0),axis=1).sum()
        if length>=3:queues.append((int(f),l,[int(v.track_id) for v in run],length,xy))
    for r in b.sort_values('s').itertuples():
        gap=np.hypot(r.east-run[-1].east,r.north-run[-1].north) if run else 0
        if not r.slow or gap>10:
            finish()
            run=[]
        if r.slow and (not run or gap>=2.5):run.append(r)
    finish()
print('routes',[(a,i) for a,i,p in paths])
print('queues',len(queues),sorted([(round(z,1),f,l,ids) for f,l,ids,z,p in queues],reverse=True)[:4])
print(k.link.value_counts(),k.lane.value_counts())
# Preserve partial exits without inventing an origin.
partials=[]
for _,b in k.groupby('part'):
    if b.route.ne('').any():continue
    north=b[b.link=='north']
    if len(north)>=3 and (b.state=='junction').any() and b.t.iloc[0]-b.t.iloc[-1]>100:
        partials.append(('junction > north',int(b.track_id.iloc[0]),b[['x','y']].to_numpy()))
        k.loc[north.index,'direction']='out'
        k.loc[north.index,'travel']='out'
        k.loc[b.index,'route']='junction > north'
        k.loc[b.index[b.link.str.contains('-')],['link','direction','travel','state']]=['','','','junction']
# The side gates extend beyond visible road. Only bind traffic supported by a path.
unresolved=(k.state=='branch')&k.direction.eq('')
k.loc[unresolved,['state','link']]=['unresolved','']
k['osm_way']=k.link.map({'NW-E':239844585,'SE-E':239844585,'SE-W':250162145,'NW-W':250162145}).astype('Int64')
k['motion']=np.select([k.ds>6,k.ds< -6],['W','E'],'uncertain')
k.loc[k.state!='corridor','motion']='uncertain'
k['approach']=k.link.str.split('-').str[0]
out.mkdir(exist_ok=True)
k['queue_candidate']=False
qrows=[]
for f,l,ids,length,xy in queues:
    k.loc[(k.source_frame==f)&k.track_id.isin(ids),'queue_candidate']=True
    qrows.append([f,l,' '.join(map(str,ids)),length])
pd.DataFrame(qrows,columns=['frame','lane','ids','centre_span_m']).to_csv(out/'slow-groups.csv',index=False)
k['approach']=k.approach.replace({'north':'upper left','south':'lower right'})
k['path_id']=k['part']
cols='source_frame track_id path_id class_name state link approach travel direction motion lane route slow queue_candidate speed_kmh lon lat osm_way'.split()
if margin:cols.append('position')
if riders:cols.extend(['center_x','center_y'])
if class_mode:cols.extend(['class_raw','class_status','queue_type'])
k[cols].to_csv(out/'tracks.csv',index=False)
g=k[k.lane!=''].groupby(['source_frame','lane']).agg(tracks=('track_id','size'),median_kmh=('speed_kmh','median'))
g.reindex(pd.MultiIndex.from_product([sorted(k.source_frame.unique()),['median','outer']],names=g.index.names)).fillna({'tracks':0}).to_csv(out/'lanes.csv')
def poly(a,b):return pixel(np.vstack([np.column_stack([gx,a]),np.column_stack([gx,b])[::-1]]))
zones={d:poly(divider,v) for d,v in edges.items()}
# The main axis across the junction is a guide, not a physical median.
grid=np.arange(lo,hi+1,5)
line=pixel(np.column_stack([grid,np.interp(grid,gx,split)]))
def segment(a,b,v):
    s=np.linspace(a,b,30)
    return pixel(np.column_stack([s,np.interp(s,gx,v)]))
lines=[segment(-750,-155,divider),segment(155,800,divider)]
features=[]
def feature(xy,role,closed=False,**kw):
    p=geographic(ground(xy))
    features.append(dict(type='Feature',properties=dict(role=role,**kw),geometry=dict(type='Polygon' if closed else 'LineString',coordinates=[p+[p[0]]] if closed else p)))
for d,v in edges.items():
    for side,a,b in [('SE',-750,-155),('NW',155,800)]:
        feature(np.vstack([segment(a,b,divider),segment(b,a,v)]),'estimated link',True,link=side+'-'+d)
if margin:feature(segment(lo,hi,curb),'painted edge')
for name,a,b in [('median',divider,split),('outer',split,curb if margin else edges['E'])]:
    feature(np.vstack([segment(lo,hi,a),segment(hi,lo,b)]),'estimated lane',True,lane=name)
for route,i,p in paths+partials:
    feature(p,'partial' if route.startswith('junction') else 'movement',track=i,route=route)
# Build local side-road spines from observed passages. A single northern exit
# is evidence of a path only, not enough to estimate a road width or lanes.
for dr in ['in','out']:
    b=k[(k.link=='south')&(k.direction==dr)]
    spine=[]
    for t in range(95,166,10):
        votes=b[(b.t-t).abs()<10].groupby('part').s.median()
        if len(votes)>=2:spine.append([votes.median(),t])
    if len(spine)>=2:
        feature(pixel(spine[::-1] if dr=='in' else spine),'side approach',travel=dr)
for f,l,ids,length,xy in queues:
    feature(xy,'slow group',frame=f,lane=l,ids=ids,centre_span_m=length)
(out/'traffic.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),allow_nan=False))
pd.DataFrame([(r,i,len(p)) for r,i,p in paths+partials],columns=['route','track_id','observations']).to_csv(out/'routes.csv',index=False)
print('partial',[(r,i) for r,i,p in partials])
