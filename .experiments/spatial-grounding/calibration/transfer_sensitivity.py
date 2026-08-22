"""Diagnostic perturbations, not confidence intervals or extra independent trials."""
from transfer import (f,other,controls,root,np,pd,pose,road_h,altitude,map_pose,middle,nearest)
from elevation_check import ellipsoid

def run():
    rows=[]
    jitter=np.random.default_rng(0).uniform(-10.,10.,(500,len(controls[6:]),2))
    for name,h in [('relative',pose.relative_altitude_m),('terrain',altitude),('joint_main',road_h)]:
        delta=map_pose(f,h)
        for profile,dem in [('flat',None),*ellipsoid.items()]:
            # Vary the relief relative to the crossing, not the assumed camera height.
            curve=middle(h,delta,dem)
            d=nearest(controls,curve)
            rows.append([name,profile,np.median(d[:6]),np.median(d[6:])])
            if profile=='cop30':
                dist=np.vstack([nearest(controls[6:]+noise,curve) for noise in jitter])
                print(name,'10px placement sensitivity, median distance p05/p95:',
                      np.percentile(np.median(dist,axis=1),[5,95]).round(1))
    out=pd.DataFrame(rows,columns='model relief straight_px bend_px'.split())
    out.to_csv(root/'transfer_sensitivity.csv',index=False)
    print(out.round(1).to_string(index=False))

if __name__=='__main__':
    run()
