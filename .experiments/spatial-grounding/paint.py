"""Recover stationary paint in a stabilized road-aligned strip."""
import cv2
import numpy as np

def strip(root,repo,mat,pixel):
    dst=root/'paint-strip.png'
    if dst.exists():return cv2.imread(str(dst),0)
    # Sample every second, skipping the three labelled snapshots.
    s,t=np.meshgrid(np.arange(180,800,.5),np.arange(-30,100,.5))
    grid=pixel(np.dstack([s,t]))/.375
    cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
    cap.set(1,9890)
    samples=[]
    for f in range(9890,10790):
        if (f-9890)%30!=12:
            assert cap.grab()
            continue
        ok,im=cap.read()
        assert ok
        xy=cv2.perspectiveTransform(grid,np.linalg.inv(mat[f])).astype('float32')
        samples.append(cv2.cvtColor(cv2.remap(im,xy,None,cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY))
    cap.release()
    r=np.percentile(samples,30,axis=0).astype('uint8')
    cv2.imwrite(str(dst),r)
    return r
def refine(root,repo,mat,pixel,gx,prior):
    a=strip(root,repo,mat,pixel).astype(float)
    ridge=a-np.maximum(np.roll(a,5,axis=0),np.roll(a,-5,axis=0))
    mask=((ridge>16)&(a>140)).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,6),'uint8'))
    candidates=[]
    for x,y,w,h,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        s=180+(x+w/2)/2
        t=(y+h/2)/2-30
        if w>=20 and w>=6*h and area>=w and abs(t-np.interp(s,gx,prior))<20:
            candidates.append((s,t))
    pts=np.asarray(sorted(candidates))
    if len(pts)<4 or np.ptp(pts[:,0])<260:
        raise ValueError("Insufficient stationary paint evidence")
    curve=np.polyfit(*pts.T,2)
    if max(abs(np.polyval(curve,pts[:,0])-pts[:,1]))>2:
        raise ValueError("Inconsistent road markings")
    print('paint anchors',pts.tolist())
    lo,hi=pts[0,0],pts[-1,0]
    # Allow a short continuation beyond the last dash, never into the junction.
    return np.polyval(curve,gx),int(lo),int(hi+35)
