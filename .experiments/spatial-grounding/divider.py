"""Local transverse registration only, using the physical road median."""
from pathlib import Path
import sys, subprocess, xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
from video_intelligence import l2

# Marked in road.jpg, 1440 x 810, before evaluating the correction.
fit=[(96,765),(165,731),(241,689),(327,647),(400,603),(480,562),(552,524)]
check=[(864,348),(963,288),(1050,238),(1128,190),(1203,148),(1300,94),(1380,47)]
cfg=l2.ProjectionConfig()
tel=l2.parse_telemetry(repo/'artifacts/l3/verified/intersection.srt',cfg)
pose=tel.iloc[(tel.time_seconds-329.996).abs().argmin()]
xy=np.array(fit+check)*3840/1440
pts=l2.project_ground_points(pd.DataFrame(xy,columns=['bottom_x','bottom_y']),cfg,pose)
P=pts[['ground_east_m_raw','ground_north_m_raw']].to_numpy()
tree=ET.parse(root/'baner.osm')
nodes={n.get('id'):np.radians([float(n.get('lon'))-pose.longitude,float(n.get('lat'))-pose.latitude])*l2.EARTH_RADIUS_M*[np.cos(np.radians(pose.latitude)),1] for n in tree.findall('node')}
ways={k:np.array([nodes[n.get('ref')] for n in tree.find(f"way[@id='{i}']").findall('nd')]) for k,i in [('E',239844585),('W',250162145)]}
def distance(p,k):
    l=ways[k]
    v=np.diff(l,axis=0)
    q=l[:-1]+np.clip(((p-l[:-1])*v).sum(1)/(v*v).sum(1),0,1)[:,None]*v
    j=np.linalg.norm(p-q,axis=1).argmin()
    u=v[j]/np.linalg.norm(v[j])
    normal=np.array([-u[1],u[0]])*(1 if k=='E' else -1)
    return (p-q[j])@normal,normal,u
def residual(p):
    return np.mean([distance(p,k)[0] for k in ways])
normal=np.mean([distance(p,k)[1] for p in P[:len(fit)] for k in ways],axis=0)
shift=-normal/np.linalg.norm(normal)*np.median([residual(p) for p in P[:len(fit)]])
print('east,north',shift)
audit=pd.DataFrame(dict(split=['fit']*len(fit)+['check']*len(check),x=xy[:,0],y=xy[:,1],before=list(map(residual,P)),after=list(map(residual,P+shift))))
print(audit.round(2))
audit.to_csv(root/'landmarks.csv',index=False)
df=pd.read_csv(root/'links.csv')
df['east2']=df.e+shift[0]
df['north2']=df.n+shift[1]
for i,g in df.groupby('id'):
    for j,r in g.iterrows():
        p=np.array([r.east2,r.north2])
        a=g[abs(g.frame-r.frame)<=30][['e','n']].to_numpy()
        d=a[-1]-a[0]
        dist={k:distance(p,k) for k in ways}
        near=min(dist,key=lambda k:abs(dist[k][0]))
        ok=[k for k,(z,_,u) in dist.items() if abs(z)<=12 and np.linalg.norm(d)>=1 and d@u>=.707107*np.linalg.norm(d)]
        df.loc[j,'near2']=near
        df.loc[j,'choice2']=ok[0] if len(ok)==1 else '?'
        df.loc[j,'offset2']=abs(dist[r.expected][0])
        df.loc[j,'offset1']=abs(distance(p-shift,r.expected)[0])
df.to_csv(root/'registered.csv',index=False)
for col in ['nearest','near2','chosen','choice2']:
    print(col,(df[col]==df.expected).sum(),(df[col]=='?').sum())
print(df.groupby('id').offset2.median(),df[['offset1','offset2']].median())
