"""Offline short-gap ID repair. Coordinates are at 1920px review width."""
from collections import Counter
import numpy as np
import pandas as pd

def join(data):
    tracks={i:b.sort_values('frame') for i,b in data.groupby('id') if len(b)>=3}
    candidates=[]
    for i,a in tracks.items():
        p=a[['x','y']].to_numpy()[-3:]
        if not np.all(np.diff(a.frame.values[-3:])==6):continue
        v=(p[-1]-p[0])/2
        for j,b in tracks.items():
            steps=(b.frame.iloc[0]-a.frame.iloc[-1])/6
            if steps not in (2,3) or not np.all(np.diff(b.frame.values[:3])==6):continue
            q=b[['x','y']].to_numpy()[:3]
            w=(q[-1]-q[0])/2
            if v@w<=0 or min(np.linalg.norm(v),np.linalg.norm(w))<2:continue
            distance=q[0]-p[-1]
            err=max(np.linalg.norm(distance-steps*u) for u in [v,w])
            if err<=6:candidates.append((i,j,int(steps)-1,err))
    # Abstain if either endpoint has another feasible continuation.
    starts=Counter(c[1] for c in candidates)
    ends=Counter(c[0] for c in candidates)
    pairs=[c for c in candidates if starts[c[1]]==ends[c[0]]==1]
    parent={b:a for a,b,_,_ in pairs}
    def first(i):
        while i in parent:i=parent[i]
        return i
    result=data.copy()
    result['id']=data.id.map(first)
    assert not result.duplicated(['id','frame']).any()
    return result,pd.DataFrame(pairs,columns=['before','after','missing','error'])
