"""Camera fit. See README.md for study names."""

from scene import cv2, np, pd, root, capfile, cfg, l2, tel, repo, transform
from terrain_fit import camera
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from elevation_check import altitude, ground, map_pose, multi_lines, controls, pose

# --- rotation ---
# Independent of road-height assumptions: match static features across the two camera attitudes.


multi = l2.parse_telemetry(root.parent/'multi.srt',cfg)
multi_file = repo/'artifacts/originals/Multi_Road_Merged.MP4'
cv2.setNumThreads(3)

def read_at(path,stream,sec):
    cap=cv2.VideoCapture(str(path))
    frame=round(sec*30000/1001)
    cap.set(1,frame)
    ok,image=cap.read()
    cap.release()
    if not ok: raise RuntimeError(path)
    p=stream.iloc[(stream.time_seconds-frame*1001/30000).abs().argmin()]
    return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),p

def intrinsic(f):
    return np.array([[f,0,1920],[0,f,1080],[0,0,1.]])

def orientation(p):
    return np.linalg.inv(intrinsic(p.focal_mm*3840*p.digital_zoom/36))@camera(p)[:,:3]

def hom(f,R):
    return intrinsic(f)@R@np.linalg.inv(intrinsic(f))

def match(a,b,R,f):
    # Prewarp the predicted overlap, then search for residual shifts using mutual matches.
    h,w=b.shape
    T=hom(f,R)
    u,v=np.meshgrid(np.arange(0,w+1,32),np.arange(0,h+1,32))
    rays=np.column_stack([u.ravel(),v.ravel(),np.ones(u.size)])@np.linalg.inv(T).T
    pixels=rays[:,:2]/rays[:,2,None]
    mask=(rays[:,2]>0)&(pixels>0).all(axis=1)&(pixels<[w,h]).all(axis=1)
    if not mask.any():return np.empty((0,4))
    x1,y1=max(u.ravel()[mask].min()-300,0),max(v.ravel()[mask].min()-300,0)
    x2,y2=min(w,u.ravel()[mask].max()+300),min(h,v.ravel()[mask].max()+300)
    crop=np.array([[1,0,-x1],[0,1,-y1],[0,0,1]])
    warped=cv2.warpPerspective(a,crop@T,(int(x2-x1),int(y2-y1)))
    sift=cv2.SIFT_create(contrastThreshold=.017)
    ka,da=sift.detectAndCompute(warped,cv2.erode(np.uint8(warped>0)*255,np.ones((23,23),np.uint8)))
    kb,db=sift.detectAndCompute(b[y1:y2,x1:x2],None)
    if da is None or db is None:return np.empty((0,4))
    bf=cv2.BFMatcher()
    reverse=bf.match(db,da)
    pairs=[(ka[i.queryIdx].pt,kb[i.trainIdx].pt) for i,j in bf.knnMatch(da,db,k=2)
           if i.distance<.8*j.distance and reverse[i.trainIdx].trainIdx==i.queryIdx]
    if not pairs:return np.empty((0,4))
    x,y=np.array(pairs).transpose(1,0,2)
    return np.c_[transform(np.linalg.inv(crop@T),x),y+[x1,y1]]

def estimate(a,b,R,verbose=False):
    matches=match(a,b,R,2700)
    x,y=matches[:,:2],matches[:,2:]
    projected=transform(hom(2700,R),x)
    if len(matches)<10:raise ValueError('Insufficient matches')
    _,inliers=cv2.estimateAffine2D(projected,y.copy(),ransacReprojThreshold=5,maxIters=5000)
    if inliers is None:raise ValueError('No consensus')
    good=matches[inliers.ravel()>0]
    good=good[np.unique(np.rint(good[:,2:]/4),axis=0,return_index=True)[1]]
    if verbose:print('matches',len(matches),'unique consensus',len(good),'span',np.ptp(good,axis=0))
    return good

def solve(points,R):
    def fun(z):
        pred=hom(z[0],Rotation.from_rotvec(z[1:]).as_matrix()@R)
        return (transform(pred,points[:,:2])-points[:,2:]).ravel()
    fit=least_squares(fun,[2650.,0,0,0],bounds=([1600,-.2,-.2,-.2],[4000,.2,.2,.2]),loss='soft_l1',x_scale='jac')
    return fit.x,np.linalg.norm(fit.fun.reshape(-1,2),axis=1)


def run_rotation():
    for sec in [0,120,240,330]:
        target=sec if sec<=multi.time_seconds.max() else 0
        out=root/f'rotation-{sec}.csv'
        if out.exists():
            continue
        cv2.setRNGSeed(0)
        a,pa=read_at(capfile,tel,sec)
        b,pb=read_at(multi_file,multi,target)
        R=orientation(pb)@orientation(pa).T
        points=estimate(a,b,R,True)
        if len(points)<10:continue
        z,errs=solve(points,R)
        print(sec,z[0],np.degrees(z[1:]),np.percentile(errs,[50,90,100]))
        np.savetxt(out,points,delimiter=',',header='source_x,source_y,target_x,target_y')


# --- angle_check ---
# Assess relative optics, keeping second-view road samples out of camera fitting.


def load_points(sec):
    first=tel.iloc[round(sec*30000/1001)]
    second=multi.iloc[round(sec*30000/1001)] if sec<300 else multi.iloc[0]
    points=np.loadtxt(root/f'rotation-{sec}.csv',delimiter=',')
    return points,orientation(second)@orientation(first).T

def relpose(z,R):
    return Rotation.from_rotvec(z[1:]).as_matrix()@R

def matrix(z,R):
    return hom(z[0],relpose(z,R))

def second_pose(z,R):
    # The reference is Intersection frame 9890, target is Multi Road frame zero.
    axes=(relpose(z,R)@orientation(pose)).T@np.array([[1,0,0],[0,0,1],[0,-1,0]]).T
    p=multi.iloc[0].copy()
    p[['gimbal_yaw_deg','gimbal_pitch_deg','gimbal_roll_deg']]=Rotation.from_matrix(axes).as_euler('ZXY',degrees=True)*[-1,1,1]
    return p

def test_optics():
    results=[]
    for sec in [0,120,240,330]:
        pts,R=load_points(sec)
        x,y=pts[:,:2],pts[:,2:]
        raw=np.linalg.norm(transform(hom(2560,R),x)-y,axis=1)
        full,err=solve(pts,R)
        folds=[]
        # Hold out bands, not random adjacent keypoints.
        for ids in np.array_split(np.argsort(x[:,0]),4):
            z,_=solve(np.delete(pts,ids,axis=0),R)
            test=np.linalg.norm(transform(matrix(z,R),x[ids])-y[ids],axis=1)
            folds.extend(test)
        results.append([sec,len(x),np.median(raw),full[0],np.median(err),np.median(folds),np.percentile(folds,95)])
    report=pd.DataFrame(results,columns='time pairs raw_px focal_px fit_med_px withheld_med_px withheld_p95_px'.split())
    report.to_csv(root/'rotation_check.csv',index=False)
    print(report.round(2).to_string(index=False))

def oblique_checks():
    from camera_fit import multi_file
    cap=cv2.VideoCapture(str(multi_file))
    ok,im=cap.read()
    cap.release()
    assert ok
    points,R=load_points(330)
    z,_=solve(points,R)
    p=second_pose(z,R)
    f=z[0]
    for h,color in [(pose.relative_altitude_m,(10,200,255)),(altitude,(255,245,10))]:
        delta=map_pose(f,h)
        lines=multi_lines(f,h,delta,ground if h==altitude else None,p)
        for line in lines:
            cv2.polylines(im,[np.int32(line)],False,(0,0,0),10,cv2.LINE_AA)
            cv2.polylines(im,[np.int32(line)],False,color,6,cv2.LINE_AA)
    for point in controls:
        cv2.circle(im,tuple(point),9,(0,0,255),-1)
    cv2.imwrite(str(root/'bend.jpg'),cv2.resize(im[470:,1400:3180],(890,845)))


def run_angle_check():
    test_optics()
    oblique_checks()


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "rotation": run_rotation,
        "angle_check": run_angle_check,
    })
