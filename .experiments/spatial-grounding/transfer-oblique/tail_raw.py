from geometry_local import *
times={'M':[160,170,185,200,220,245,270,295],'I':[311,318,330,342,356,368,382,395],'O':list(range(0,90,6))}
for k,ts in times.items():
    d=np.load(out/(k+'-road.npz'))
    a=d['roads']
    if k=='I':a=a[:,::-1]
    strips=[]
    for t in ts:
        b=np.vstack([np.zeros((22,64,3),np.uint8),a[5*t].copy() if k=='O' else a[list(d['frames']).index(t*30)].copy()])
        cv2.putText(b,str(t),(2,16),0,.5,(255,255,255))
        b[22::20,:5]=[0,255,255]
        strips.append(b)
    cv2.imwrite(str(out/(k+'-tail.jpg')),np.hstack(strips))
