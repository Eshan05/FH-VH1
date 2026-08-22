from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from gap_join import join
marks=json.loads(Path('hold/marks.json').read_text())
marks['Fresh']=json.loads(Path('gap/marks.json').read_text())
for name,refs in marks.items():
    out=Path('gap')/name
    out.mkdir(exist_ok=True,parents=True)
    src=out if name=='Fresh' else Path('hold')/name
    d=pd.read_csv(src/'motion.csv')
    z,pairs=join(d)
    z.to_csv(out/'joined.csv',index=False)
    pairs.to_csv(out/'joins.csv',index=False)
    print(name,len(pairs),pairs.round(1).values.tolist()[:12])
    rows=[]
    for j in range(5):
        labels=[k for k,v in refs.items() if v[j]]
        g=d[d.frame==36*j]
        pts=np.array([refs[k][j] for k in labels])
        dist=np.linalg.norm(pts[:,None]-g[['x','y']].to_numpy()[None],axis=2)
        r=7 if name=='Multi_Road' else 13
        match=dict(zip(*linear_sum_assignment(np.where(dist<=r,dist,1e5))))
        for a,key in enumerate(labels):
            ix=g.index[match[a]] if a in match and dist[a,match[a]]<=r else None
            rows.append([key,j*6,d.at[ix,'id'] if ix is not None else 0,z.at[ix,'id'] if ix is not None else 0])
    audit=pd.DataFrame(rows,columns=['target','step','old','new'])
    audit.to_csv(out/'audit.csv',index=False)
    print('hits',sum(audit.new>0),len(audit))
    for col in ['old','new']:
        hits=audit[audit[col]>0]
        print(col,'fragmented',sum(hits.groupby('target')[col].nunique()>1),'shared',sum(hits.groupby(col).target.nunique()>1))
    if name!='Intersection':print(audit.pivot(index='target',columns='step',values='new').fillna(-1).astype(int))
