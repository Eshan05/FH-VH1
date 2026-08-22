from pathlib import Path
import pandas as pd,numpy as np,json
root=Path(__file__).resolve().parent
base=root.parents[2]/'artifacts/l3/approach30'
l3=pd.read_csv(base/'kinematics.csv')
l4=pd.read_csv(root.parent/'rider-flow/tracks.csv')
marks=json.loads((root/'marks.json').read_text())
rows=[]
for start,objects in marks.items():
    for obj,points in objects.items():
        cls=obj.split('-')[0]
        radius={'person':7,'motorcycle':10,'bus':35,'auto':14}.get(cls,17)
        for i,p in enumerate(points):
            if not p:continue
            f=int(start)+72*i
            x,y=p if i==1 else [p[0]/.7,(p[1]-504*(i==2))/.7]
            for stage,data in [('L3',l3),('L4',l4)]:
                g=data[data.source_frame==f]
                d=np.hypot(g.center_x/3-x,g.center_y/3-y)
                near=g.loc[d[d<=radius].sort_values().index]
                a=near.iloc[0] if len(near) else None
                rows.append([stage,start,obj,f,x,y,len(near),a.track_id if a is not None else 0,a.class_name if a is not None else 'miss',round(d.min(),2)])
audit=pd.DataFrame(rows,columns=['stage','clip','target','frame','x','y','nearby','id','label','distance'])
audit.to_csv(root/'checks.csv',index=False)
for (start,obj),a in audit.groupby(['clip','target']):
    print(start,obj,*[' '.join(str(t.id)+t.label[:3] for t in a[a.stage==s].itertuples()) for s in ('L3','L4')])
print('shared',audit[audit.id!=0].duplicated(['stage','frame','id']).sum())
bus=l4[l4.track_id.isin([80,82,278])]
print('bus',bus.groupby('source_frame').size().value_counts())
for col in ['lane','queue_candidate','link']:
    g=bus[bus[col] if col=='queue_candidate' else bus[col].notna()]
    print(col,len(g),len(g)-g.source_frame.nunique())
print(bus.pivot_table(index='source_frame',columns='track_id',values='lane',aggfunc='first').value_counts(dropna=False))
print('facade',len(l4[l4.track_id.isin([177,245,265,313])]))
stats=[]
for name,d in [('L3',l3),('L4',l4)]:
    for c,g in d.groupby('class_name'):
        stats.append([name,c,len(g),g.track_id.nunique(),g.speed_kmh.notna().sum(),g.speed_kmh.max(),g.get('link',pd.Series(dtype=str)).count()])
pd.DataFrame(stats,columns=['stage','class','rows','ids','speed_rows','max_speed','linked']).to_csv(root/'classes.csv',index=False)
