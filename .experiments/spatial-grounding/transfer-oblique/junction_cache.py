from geometry_local import *
cv2.setNumThreads(2)
c=cv2.VideoCapture("artifacts/originals/Intersection_Merged.MP4")
c.set(1,9890)
ref=cv2.resize(c.read()[1],(1280,720),interpolation=cv2.INTER_AREA)
cv2.imwrite(str(out/'overview.jpg'),ref)
gray=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
pts=cv2.goodFeaturesToTrack(gray,900,.01,10)
c.set(1,0)
stats=[]
dest=out/'junction'
dest.mkdir(exist_ok=True)
for f in range(0,11971,6):
    ok,a=c.read()
    assert ok
    for _ in range(5):c.grab()
    b=cv2.resize(a,(1280,720),interpolation=cv2.INTER_AREA)
    p,status,_=cv2.calcOpticalFlowPyrLK(gray,cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),pts,None)
    valid=status.ravel().astype(bool)
    train=valid & (np.arange(len(pts))%4!=0)
    test=valid & ~train
    h,inliers=cv2.estimateAffinePartial2D(p[train],pts[train],ransacReprojThreshold=1.5)
    err=np.linalg.norm(cv2.transform(p[test],h)-pts[test],axis=2)
    stats.append([f,int(inliers.sum()),float(np.median(err))])
    assert cv2.imwrite(str(dest/f'{f}.jpg'),cv2.warpAffine(b,h,(1280,720)),[1,92])
pd.DataFrame(stats,columns=['frame','inliers','error']).to_csv(out/'junction_registration.csv',index=False)
print(np.max(stats,axis=0),np.min(stats,axis=0))
