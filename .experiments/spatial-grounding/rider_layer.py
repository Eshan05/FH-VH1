"""Replace only motorcycle observations after fitting the reference map."""
import cv2
import numpy as np
import pandas as pd
from gap_join import join
from motion_rule import link

def replace_riders(base,out,mat,R,s0,mid):
    out.mkdir(exist_ok=True)
    raw={f:np.load(out.parent/'rider-cache'/f'{f}.npy').astype(float)
         for f in sorted(base.source_frame.unique())}
    assert len(raw)==150
    fragments=link(raw)
    fragments[['x','y']]/=2
    joined,pairs=join(fragments)
    pairs.to_csv(out/'joins.csv',index=False)
    joined['fragment']=fragments.id
    joined[['x','y']]*=2
    joined.to_csv(out/'riders.csv',index=False)
    other=base[base.class_name!='motorcycle'].copy()
    r=joined.rename(columns={'frame':'source_frame','x':'center_x','y':'center_y'})
    r['track_id']=r.id+10000
    r['part']=r.id+int(base.part.max())
    r['class_name']='motorcycle'
    # No speed from sparse centres: L2 uses smoothed ground contact points.
    r['speed_kmh']=np.nan
    for f,g in r.groupby('source_frame'):
        xy=cv2.perspectiveTransform(g[['center_x','center_y']].to_numpy()[None],mat[f])[0]
        r.loc[g.index,['x','y']]=xy*.375
    r[['s','t']]=r[['x','y']].to_numpy()@R-[s0,mid]
    r=r.sort_values(['track_id','source_frame'])
    for field in ['s','t']:
        v=r.groupby('part')[field]
        r['d'+field]=v.shift(-3)-v.shift(3)
    assert other.track_id.max()<10000
    cols='source_frame track_id part class_name center_x center_y x y s t ds dt speed_kmh'.split()
    return pd.concat([other[cols],r[cols]],ignore_index=True)
