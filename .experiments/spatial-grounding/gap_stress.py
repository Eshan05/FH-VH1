from gap_join import join
import pandas as pd
from pathlib import Path
out=Path('gap/Fresh')
d=pd.read_csv(out/'motion.csv')
audit=pd.read_csv(out/'audit.csv')
rows=[]
for target,g in audit.groupby('target'):
    assert g.old.nunique()==1 and g.old.iloc[0]>0
    tid=g.old.iloc[0]
    t=d[d.id==tid]
    for missing in (1,2):
        mid=(len(t)-missing)//2
        if mid<3:continue
        cut=d.drop(t.index[mid:mid+missing]).copy()
        replacement=d.id.max()+1
        cut.loc[t.index[mid+missing:],'id']=replacement
        result,pairs=join(cut)
        a=result.loc[t.index[0],'id']
        b=result.loc[t.index[-1],'id']
        other=not set(cut.loc[result.id.isin([a,b]),'id']).issubset({tid,replacement})
        rows.append([target,missing,a==b,other])
stress=pd.DataFrame(rows,columns=['target','hidden','recovered','other_id_in_chain'])
stress.to_csv(out/'stress.csv',index=False)
print(stress.to_string(index=False))
# Reject competing continuations, excessive gaps and opposite directions.
for paths in [[(4,20,5),(4,21,5)],[(6,30,5)],[(4,20,-5)]]:
    sample=pd.DataFrame([(6*(start+k),i,x+k*v,0) for i,(start,x,v) in enumerate([(0,0,5)]+paths) for k in range(3)],columns=['frame','id','x','y'])
    assert join(sample)[1].empty
