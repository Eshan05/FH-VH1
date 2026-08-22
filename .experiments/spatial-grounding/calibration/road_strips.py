"""Inspect pavement on both sides of the road, without using lane-check labels."""
from register import np,pd,cv2,root,repo,capfile,json,en,features,H,transform,dividers
from scene import l2,pose

out=root.parent/'road-flow'
src=root.parent/'class-flow'
cal=json.loads((root/'road-fit.geojson').read_text())['calibration']
T=np.array(cal['pixel_to_local_en'])
model=T@np.linalg.inv(H)

def ll(xy):
    return np.round(np.degrees(np.asarray(xy)/l2.EARTH_RADIUS_M/[np.cos(np.radians(pose.latitude)),1])+[pose.longitude,pose.latitude],8)

def stabilization():
    m={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
    m[cal['reference_frame']]=np.eye(3)
    return m

def lanes():
    for a in features:
        if a['properties']['role']=='estimated lane':
            p=en(a['geometry']['coordinates'][0][:-1])
            edge1,edge2=np.split(transform(model,p),2)
            yield a['properties']['lane'],edge1,edge2[::-1]

def basis():
    p=transform(model,np.vstack(list(dividers.values())))
    u=np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0]
    u*=np.sign(u[0])
    v=np.array([-u[1],u[0]])
    near=[q[np.argmin(np.linalg.norm(q-p.mean(0),axis=1))] for d in dividers.values() for q in [transform(model,d)]]
    return np.mean(near,axis=0),u,v

def strip_matrix(ppm):
    center,u,v=basis()
    s=(transform(model,np.vstack(list(dividers.values())))-center)@u
    width=int(np.ceil(s.max()-s.min()+6)*ppm)
    height=26*ppm
    m=np.eye(3)
    m[:2,:2]=np.array([u,-v])*ppm
    m[:2,2]=[(-s.min()+3)*ppm,height/2]-m[:2,:2]@center
    return m,width,height

def strip():
    ppm=16
    m,w,h=strip_matrix(ppm)
    target=out/'road-strip.png'
    if target.exists():
        return cv2.imread(str(target),0),m
    out.mkdir(exist_ok=True)
    k=pd.read_csv(src/'tracks.csv')
    frames=sorted(k.source_frame.unique())[2::5]
    mats=stabilization()
    cap=cv2.VideoCapture(str(capfile))
    cap.set(1,int(frames[0]))
    prev=frames[0]-1
    result=[]
    try:
        for f in frames:
            for _ in range(prev+1,f):
                if not cap.grab():raise IOError('Truncated input')
            ok,image=cap.read()
            if not ok:raise IOError(f)
            plane=cv2.warpPerspective(image,m@T@mats[f],(w,h))
            result.append(cv2.cvtColor(plane,cv2.COLOR_BGR2GRAY))
            prev=f
    finally:
        cap.release()
    gray=np.percentile(result,30,axis=0).astype('uint8')
    cv2.imwrite(str(target),gray)
    return gray,m

if __name__=='__main__':
    cv2.setNumThreads(3)
    gray,m=strip()
    pic=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for label,line in dividers.items():
        points=transform(m@model,line)
        print(label,points[[0,-1]])
        cv2.polylines(pic,[np.int32(points)],False,(70,230,255),2,16)
    for name,a,b in lanes():
        print(name,np.percentile(np.linalg.norm(a-b,axis=1),[0,50,100]))
        for p in [a,b]:
            cv2.polylines(pic,[np.int32(transform(m,p))],False,(225,239,80),2,16)
    cv2.imwrite(str(out/'road-strip-edges.jpg'),pic)
