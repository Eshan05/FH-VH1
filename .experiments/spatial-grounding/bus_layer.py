"""Offline large-bus consolidation, before computing lane and group counts."""
import numpy as np
import pandas as pd
from video_intelligence import l2

def families(data):
    groups={}
    for i,g in data.groupby('track_id'):
        if not g.class_name.eq('bus').all():continue
        if ((g.x2-g.x1)*(g.y2-g.y1)).median()<.01*1280**2:continue
        groups[i]=g.set_index('source_frame').sort_index()
    parent={i:i for i in groups}
    def rep(i):
        while parent[i]!=i:i=parent[i]
        return i
    blocked=set()
    candidates=[]
    for i,a in groups.items():
        for j,b in groups.items():
            if j<=i:continue
            common=a.index.intersection(b.index)
            if not len(common):continue
            x,y=a.loc[common],b.loc[common]
            def area(z):return (z.x2-z.x1)*(z.y2-z.y1)
            def overlap(c):return (np.minimum(x[c+'2'],y[c+'2'])-np.maximum(x[c+'1'],y[c+'1'])).clip(lower=0)
            ios=overlap('x')*overlap('y')/np.minimum(area(x),area(y))
            def travel(z):
                xy=z[['x','y']].to_numpy()
                return xy[-3:].mean(0)-xy[:3].mean(0)
            u,v=travel(x),travel(y)
            if len(common)>=6 and ios.median()>=.60 and ios.min()>.35 and min(np.linalg.norm(u),np.linalg.norm(v))>15 and u@v>.9*np.linalg.norm(u)*np.linalg.norm(v):
                candidates.append((ios.median(),i,j))
            else:blocked.add((i,j))
    for _,i,j in sorted(candidates,reverse=True):
        a,b=rep(i),rep(j)
        if a==b or any({rep(x),rep(y)}=={a,b} for x,y in blocked):continue
        parent[b]=a
    return [s for i in groups if i==rep(i) and len(s:=[j for j in groups if rep(j)==i])>1]

def consolidate(data,out,repo,pose,cfg,mat,R,s0,mid):
    out.mkdir(exist_ok=True)
    rows=[]
    for ids in families(data):
        src=data[data.track_id.isin(ids)]
        canonical=src.track_id.value_counts().idxmax()
        b=src.groupby('source_frame').agg(x1=('x1','min'),y1=('y1','min'),x2=('x2','max'),y2=('y2','max'),
            time_seconds=('time_seconds','first'),processed_frame=('processed_frame','first'),
            members=('track_id',lambda v:' '.join(map(str,v)))).reset_index()
        b['track_id']=canonical
        b['bottom_x']=b['center_x']=(b.x1+b.x2)/2
        b['bottom_y']=b.y2
        b['center_y']=(b.y1+b.y2)/2
        b,_=l2.stabilize_track_points(b,repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',9890)
        b=l2.calculate_kinematics(l2.project_ground_points(b,cfg,pose),cfg)
        assert len(b)==src.source_frame.nunique() and b.kinematics_valid.all()
        b['class_name']='bus'
        # Reuse retired segment keys so unrelated rider path IDs stay stable.
        keys=src.part.unique()
        assert b.segment_id.nunique()<=len(keys)
        b['part']=b.segment_id.map(dict(zip(b.segment_id.unique(),keys)))
        xyz=np.array([mat[f] for f in b.source_frame])@np.c_[b.center_x,b.center_y,np.ones(len(b))][:,:,None]
        b[['x','y']]=xyz[:,:2,0]/xyz[:,2,0,None]*.375
        b[['s','t']]=b[['x','y']].to_numpy()@R-[s0,mid]
        for field in ['s','t']:
            # Tile fragments entering/leaving a union can shift its centre.
            # Stabilise only the direction cue, not the measured positions.
            smooth=b.groupby('part')[field].transform(lambda v:v.rolling(5,center=True,min_periods=1).median())
            g=smooth.groupby(b.part)
            b['d'+field]=g.shift(-3)-g.shift(3)
        rows.append(b)
        data=pd.concat([data[~data.track_id.isin(ids)],b],ignore_index=True)
    if rows:pd.concat(rows).to_csv(out/'merged.csv',index=False)
    return data.sort_values(['track_id','source_frame'])
