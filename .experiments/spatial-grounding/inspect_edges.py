import sys
sys.argv.append('--paint')
from discover import *
dst=root/'cross.png'
if not dst.exists():
    s,t=np.meshgrid(np.arange(-750,800),np.arange(-110,110,.5))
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
    cv2.imwrite(str(dst),np.percentile(samples,30,axis=0).astype('uint8'))
for s in [-600,-450,-300,300,450,600]:
    print(s,'geometry',np.round([np.interp(s,gx,v) for v in [edges['W'],divider,split,edges['E']]],1))
    for d in ['E','W']:
        b=k[(k.s-s).abs().lt(50)&k.direction.eq(d)&k.ds.abs().gt(6)]
        print(d,sorted(b.groupby('track_id').t.median().round().astype(int).tolist()))
