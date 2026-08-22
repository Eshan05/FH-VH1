"""Assess relative optics, keeping second-view road samples out of camera fitting."""
from rotation import solve, orientation, hom, Rotation, pd, np, root, tel, multi, transform
from elevation_check import altitude, ground, map_pose, multi_lines, controls, pose
from scene import cv2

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
    from rotation import multi_file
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

if __name__=='__main__':
    test_optics()
    oblique_checks()
