from geometry_local import *
cv2.setNumThreads(2)
for k,name in [('M','Multi_Road'),('I','Intersection')]:
    D=data('M' if k=='M' else 'extended')
    c=cv2.VideoCapture(f'artifacts/originals/{name}_Merged.MP4')
    c.set(1,min(D))
    if k=='M':corners=quad[[3,2,1,0]]
    else:
        axes=[b.axis for b,p in stream(k).lanes if b.key.startswith("NW-E/paint")]
        v=(axes[1]-axes[0])/2
        corners=np.vstack([(axes[0]-v)[[0,-1]],(axes[1]+v)[[-1,0]]])[[0,3,2,1]]
    dst=np.float32([[0,0],[64,0],[64,320],[0,320]])
    roads=[];views=[];mats=[]
    for f,(h,*_) in D.items():
        ok,a=c.read()
        assert ok
        for _ in range(5):c.grab()
        H=h if k=='M' else mapping(k,h)
        poly=transform(np.linalg.inv(H),corners)
        if f==min(D):print(k,poly,flush=True)
        mat=cv2.getPerspectiveTransform(np.float32(poly),dst)
        roads.append(cv2.warpPerspective(a,mat,(64,320)))
        x,y,w,r=(2540,400,448,448) if k=='M' else (2240,0,1600,1200)
        size=(448,448) if k=='M' else (640,480)
        views.append(cv2.resize(a[y:y+r,x:x+w],size,interpolation=cv2.INTER_AREA))
        mats.append(mat@np.array([[w/size[0],0,x],[0,r/size[1],y],[0,0,1]]))
    np.savez(out/(k+'-road.npz'),frames=list(D),roads=roads,views=views,mats=mats)
    c.release()
