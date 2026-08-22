from pathlib import Path
import sys
import numpy as np,pandas as pd
from footprint import fit,band
out=Path(__file__).resolve().parent
root=out.parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
from video_intelligence import l2
src=repo/'artifacts/l3/approach30'
d=pd.read_csv(root/'class-flow/tracks.csv')
l3=pd.read_csv(src/'kinematics.csv')
merged=pd.read_csv(root/'class-flow/merged.csv')
keys=['track_id','source_frame']
box=keys+['x1','y1','x2','y2']
boxes=pd.concat([l3[~l3.track_id.isin(merged.track_id)],merged,pd.read_csv(out/'restored.csv')])[box]
v=d.merge(boxes,on=keys,how='left',validate='1:1').sort_values(keys).reset_index(drop=True)
cfg=l2.ProjectionConfig()
ts=l2.parse_telemetry(repo/'artifacts/l3/verified/intersection.srt',cfg)
pose=ts.iloc[(ts.time_seconds-l3.time_seconds.min()).abs().argmin()]
mat={int(row[0]):row[1:].reshape(3,3) for row in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mat.setdefault(int(l3.source_frame.min()),np.eye(3))
m=np.stack([mat[f] for f in v.source_frame])
def project(dx,dy):
    uv=np.c_[v.center_x+dx,v.center_y+dy,np.ones(len(v))]
    z=np.einsum('ijk,ik->ij',m,uv)
    p=pd.DataFrame(z[:,:2]/z[:,2,None],columns=['bottom_x','bottom_y'])
    return l2.project_ground_points(p,cfg,pose)[['ground_east_m_raw','ground_north_m_raw']].to_numpy()
xy=project(0,0)
J=np.linalg.inv(np.stack([project(1,0)-xy,project(0,1)-xy],axis=2))
v[['e','n']]=xy
pos=v.groupby('path_id')[['e','n']]
delta=(pos.shift(-3)-pos.shift(3)).to_numpy()
dist=np.linalg.norm(delta,axis=1)
heading=delta/np.maximum(dist[:,None],1e-6)
ok=(dist>=2)&(v.x1>0)&(v.y1>0)&(v.x2<cfg.frame_width-1)&(v.y2<cfg.frame_height-1)
extents=np.c_[v.x2-v.x1,v.y2-v.y1]
v['span']=np.linalg.norm(extents,axis=1)/np.sqrt(abs(np.linalg.det(J)))
v.loc[(v.x1<=1)|(v.y1<=1)|(v.x2>=cfg.frame_width-2)|(v.y2>=cfg.frame_height-2),'span']=np.nan
spans=v.groupby('track_id').span.agg(['median','count'])
on_road=v.state.isin(['corridor','junction','branch'])
controls=v[on_road&v.class_name.eq('car')&v.class_status.eq('unchanged')].track_id.unique()
pool=spans.loc[spans.index.isin(controls)&spans['count'].ge(10),'median']
anchor=pool.median() if len(pool)>=5 else np.nan
print('anchor',anchor)
rows=[]
for tid,g in v.groupby('track_id'):
    cls=g.class_name.iloc[0]
    ratio=spans.loc[tid,'median']/anchor
    i=g.index[ok[g.index]]
    r=dict(track_id=tid,class_name=cls,support=len(i),size='unknown',basis='insufficient')
    if not on_road.loc[g.index].any():
        r['basis']='outside network'
    elif spans.loc[tid,'count']>=6 and np.isfinite(ratio):
        r.update(size=band(ratio),basis='relative span')
    elif cls=='motorcycle':
        r.update(size='small',basis='type only')
    if len(i)>=6 and r['basis']=='relative span' and cls not in ('tricycle','motorcycle'):
        heights=(1.8,3.6) if cls in ('truck','bus') else (1.2,2.2)
        r.update(fit(extents[i],J[i],heading[i],xy[i]/pose.relative_altitude_m,heights))
    rows.append(r)
    r['relative_span']=ratio
summary=pd.DataFrame(rows)
summary.to_csv(out/'vehicles.csv',index=False)
tracks=d.merge(summary,on=['track_id','class_name'],validate='m:1')
tracks.to_csv(out/'tracks.csv',index=False)
# Keep non-L4 observations separate: a person label can also be a rider.
extra=l3[l3.class_name.isin(['person','bicycle'])].copy()
extra['size']=extra.class_name.map({'person':'pedestrian','bicycle':'small'})
extra['basis']='type only'
extra[keys+['center_x','center_y','class_name','size','basis']].to_csv(out/'non_l4.csv',index=False)
road=tracks[tracks.state.isin(['corridor','junction','branch'])]
counts=road.groupby(['source_frame','size']).size().unstack(fill_value=0)
counts.to_csv(out/'traffic.csv')
print(pd.crosstab(summary.class_name,summary['size']))
print('Metric candidates',summary.length_m.notna().sum())
print(pd.crosstab(summary.class_name,summary.basis))
print(summary.groupby('class_name').relative_span.describe().round(2))
print(summary[summary.track_id.isin([35,80,82,121,136,149,314,328,100,123,131,367,64])].round(2).to_string(index=False))
