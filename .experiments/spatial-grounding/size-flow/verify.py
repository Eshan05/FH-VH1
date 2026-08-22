from pathlib import Path
import numpy as np,pandas as pd
from footprint import fit,band
out=Path(__file__).resolve().parent
d=pd.read_csv(out/'tracks.csv',low_memory=False)
base=pd.read_csv(out.parent/'class-flow/tracks.csv')
pd.testing.assert_frame_equal(base,d[base.columns])
assert d.groupby('track_id')['size'].nunique().max()==1
assert d.length_m.notna().equals(d.width_m.notna())
g=d[d.state.isin(['corridor','junction','branch'])]
counts=pd.read_csv(out/'traffic.csv',index_col=0)
assert np.array_equal(counts.sum(axis=1),g.groupby('source_frame').size())
print(len(d),len(counts),g.groupby('basis').track_id.nunique().to_dict(),g.groupby('size').track_id.nunique().to_dict())
# Known cuboids with different camera scales, anisotropy and headings.
t=np.linspace(.1,1.5,18)
u=np.c_[np.cos(t),np.sin(t)]
side=u[:,::-1]*[-1,1]
z=np.tile([.15,.42],(len(u),1))
for scale in [8,20,45]:
    j=np.tile([[scale,.1*scale],[0,.8*scale]],(len(u),1,1))
    for length,width in [(4.5,1.8),(9,2.4)]:
        ext=np.abs(j@np.stack([u,side,z],axis=2))@[length,width,1.6]
        r=fit(ext,j,u,z,(1.3,1.9))
        assert np.allclose([r['length_m'],r['width_m']],[length,width],atol=.01)
assert band(np.nan)=='unknown'
assert np.isnan(fit(ext,j,np.tile([1,1],(len(u),1)),z,(1.3,1.9))['width_m'])
print('Projection checks passed')
