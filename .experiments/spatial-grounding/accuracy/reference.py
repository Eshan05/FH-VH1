import numpy as np
from blind import sets,lanes
def inside(region,x,y):
    if region=='W':return (x>=300)&(x<560)&(y+.60*x>=355)&(y+.60*x<425)
    if region=='L':return (x>=50)&(x<520)&(y>=30)&(y<300)&(y+.48*x>=230)
    return (x>=(210 if region=='B' else 200))&(x<(642 if region=='B' else 590))&(y+.64*x>=457)&(y+.64*x<540)

def offset(region):
    return (160,600) if region=='L' else (1200,0)

def picks(samples=sets):
    for start,(region,interval,ids) in samples.items():
        for i in range(len(ids[0][-1])):
            b=[]
            for tag,(name,w,h,lane,points) in enumerate(ids):
                if points[i] is None:continue
                x,y=points[i]
                if not inside(region,x,y):continue
                b.append((tag,name,[x-w/2,y-h/2,x+w/2,y+h/2],lane[i]))
            yield start,start+interval*i,region,b

if __name__=='__main__':
    from pathlib import Path
    import cv2
    d=Path(__file__).resolve().parent
    cap=cv2.VideoCapture(str(d.parents[2]/'artifacts/originals/Intersection_Merged.MP4'))
    for start,f,r,b in picks():
        cap.set(1,f)
        ok,a=cap.read()
        x,y=offset(r)
        a=cv2.resize(a,(1920,1080))[y:y+400,x:x+(560 if r=='L' else 720)].copy()
        yy,xx=np.indices(a.shape[:2])
        mask=inside(r,xx,yy)
        a[~mask]//=3
        for tag,name,box,lane in b:
            p,q=np.int32(box).reshape(2,2)
            cv2.rectangle(a,p,q,(0,230,255),1)
            cv2.putText(a,name[0]+str(tag),p,0,.4,(0,230,255))
        cv2.imwrite(str(d/f"label-{f}.jpg"),a)
