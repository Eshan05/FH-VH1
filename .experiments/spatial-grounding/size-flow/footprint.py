"""Estimate vehicle footprint from a track of axis-aligned silhouettes."""
import numpy as np
from scipy.optimize import least_squares

def fit(extents, projection, heading, altitude_vector, height_range):
    # Linearised cuboid silhouette: each dimension contributes its absolute
    # projected span along each image axis. Height is not a ground distance.
    side=heading[:,::-1]*[-1,1]
    axes=np.stack([heading,side,altitude_vector],axis=2)
    spans=np.abs(projection@axes)
    a=spans.reshape(-1,3)
    y=extents.ravel()
    def solve(h):
        res=least_squares(lambda v:(a[:,:2]@v+a[:,2]*h-y)/np.maximum(y,1),
                          [3.,1.4],bounds=([.5,.35],[22,3.6]),loss='soft_l1',f_scale=.08)
        return res.x,np.median(abs(res.fun))
    estimates=[solve(h) for h in (height_range[0],np.mean(height_range),height_range[1])]
    (length,width),err=estimates[1]
    bounds=np.array([v for v,_ in estimates])
    cond=np.linalg.cond(a[:,:2])
    # This solver is for enclosed road vehicles only, not riders.
    valid=(err<.15 and cond<10 and 2.5<=length<=20 and 1.3<=width<=3.0
           and 1.65<=length/width<=6 and np.ptp(bounds[:,0])<1.5)
    return dict(length_m=length if valid else np.nan,width_m=width if valid else np.nan,
                residual=err,condition=cond,height_sensitivity_m=np.ptp(bounds[:,0]))

def band(ratio,small_limit=.60,large_limit=1.30):
    if not np.isfinite(ratio) or ratio<=0:return 'unknown'
    return 'small' if ratio<small_limit else 'medium' if ratio<large_limit else 'large'
