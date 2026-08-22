"""Offline mixed-label decisions; no reference labels or track IDs in rules."""
import numpy as np
import pandas as pd

def classify(d):
    d=d.copy()
    d['diag']=np.hypot(d.x2-d.x1,d.y2-d.y1)
    groups=d.groupby('track_id')
    sizes=groups[['diag','center_y']].median()
    cars=sizes[(groups.class_name.nunique()==1)&(groups.class_name.first()=='car')&(groups.size()>=10)]
    rows=[]
    for tid,g in groups:
        votes=g.class_name.value_counts()
        if len(votes)==1:continue
        labels=set(votes.index)
        mode=votes.index[0]
        score=votes.iloc[0]/len(g)
        local=cars.loc[(cars.center_y-sizes.loc[tid,'center_y']).abs().nsmallest(12).index]
        scale=sizes.loc[tid,'diag']/local.diag.median() if len(local)>=5 else np.nan
        decision,reason='unresolved','mixed evidence'
        if len(g)<5:
            reason='too short'
        elif 'tricycle' in labels and scale<.8:
            decision,reason='tricycle','compact + three-wheeler evidence'
        elif 'bus' in labels and scale>1.4 and votes.bus>=3:
            decision,reason='bus','large + sustained bus evidence'
        elif labels=={'car','van'} and mode=='car' and score>=.8:
            decision,reason='car','dominant passenger car'
        elif labels<= {'truck','van','car'} and mode=='truck' and score>=.9:
            decision,reason='truck','dominant truck'
        rows.append((tid,len(g),mode,round(score,3),round(scale,3),decision,reason))
    return pd.DataFrame(rows,columns=['track_id','samples','majority','share','relative_size','decision','reason'])

def apply_classes(k,src,out):
    xy=pd.read_csv(src/'kinematics.csv',usecols=['source_frame','track_id','x1','y1','x2','y2'])
    data=k[k.class_name!='motorcycle'].merge(xy,on=['source_frame','track_id'],validate='1:1')
    choices=classify(data)
    choices.to_csv(out/'decisions.csv',index=False)
    k['class_raw']=k.class_name
    k['class_name']=k.track_id.map(choices.set_index('track_id').decision).fillna(k.class_raw)
    k['class_status']=np.select([k.class_name.eq('unresolved'),k.track_id.isin(choices.track_id)],['review','resolved'],'unchanged')
    # Exact body type is not required when every candidate qualifies.
    allowed=['car','van','bus','truck']
    agreed=k.class_raw.isin(allowed).groupby(k.track_id).transform('all')
    k['queue_type']=k.class_name.isin(allowed)|(k.class_name.eq('unresolved')&agreed)
