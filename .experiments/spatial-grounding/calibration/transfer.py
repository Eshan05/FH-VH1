"""Test transferring scale from the junction to the oblique view, with no fitting to the test points."""
from camera_fit import load_points, solve, second_pose
from elevation_check import (altitude,ground,map_pose,second_errors,residuals,controls,
    np,pd,root,pose,least_squares,arms,raw_marks,sat_ref,transform,local_map,cars)

points,R=load_points(330)
z,errs=solve(points,R)
f=z[0]
other=second_pose(z,R)
far=pd.read_csv(root/'multi_far_check.csv').to_numpy()

def by_arm(f,keys):
    def error(x):
        q=residuals(f,x[0])
        return np.concatenate([q[k] for k in keys])
    out=least_squares(error,[90],bounds=(40,160),loss='soft_l1')
    if not out.success or out.active_mask.any():raise ValueError('Unconstrained height')
    return out.x[0]

road_h=by_arm(f,arms)

def variants():
    yield 'relative',pose.relative_altitude_m
    yield 'terrain',altitude
    yield 'joint_main',road_h
    for label in [*arms,'branch']:
        yield label,by_arm(f,[label])

def middle(h,delta,profile=ground,p=other):
    # Midpoint between the projected carriageways at each scanline; mask missing spans.
    scan=np.column_stack([np.zeros(2160),np.arange(2160)])
    scan[:,0]=second_errors(f,h,delta,profile,p,scan)
    return scan[np.isfinite(scan[:,0])]

def nearest(uv,curve):
    # A horizontal difference exaggerates error on a nearly horizontal bend.
    # Also measure the closest point on the sampled curve, to within a scanline.
    return np.min(np.linalg.norm(uv[:,None,:]-curve[None,:,:],axis=2),axis=1)

def check():
    rows=[]
    records=[]
    test=np.vstack([controls,far])
    for name,h in variants():
        delta=map_pose(f,h)
        marks=np.linalg.norm(transform(local_map(f,h,delta),raw_marks)-sat_ref,axis=1)
        # All hypotheses receive the same longitudinal elevation profile.
        residual=second_errors(f,h,delta,ground,other,test)
        distances=nearest(test,middle(h,delta))
        region=['straight']*6+['bend']*4+['far']*len(far)
        row={'model':name,'h_m':h,'delta_e':delta[0],'delta_n':delta[1],'yaw':delta[2],
             'car_ratio':cars(f,h),'marks_m':np.median(marks)}
        for group in ['straight','bend','far']:
            sample=residual[np.array(region)==group]
            row[group+'_coverage']=np.isfinite(sample).sum()
            row[group+'_px']=np.nanmedian(abs(sample)) if np.isfinite(sample).any() else np.nan
            row[group+'_nearest_px']=np.median(distances[np.array(region)==group])
        rows.append(row)
        for (x,y),reg,r,d in zip(test,region,residual,distances):
            records.append([name,reg,x,y,r,d])
    result=pd.DataFrame(rows)
    result.to_csv(root/'transfer_results.csv',index=False)
    pd.DataFrame(records,columns='model region x y signed_x_error_px nearest_px'.split()).to_csv(root/'transfer_points.csv',index=False)
    print('Focal:',f,'arms:',{k:len(v) for k,v in arms.items()})
    print(result.round(2).to_string(index=False))

if __name__=='__main__':
    check()
