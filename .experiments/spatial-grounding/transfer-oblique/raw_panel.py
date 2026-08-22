from geometry_local import *
for k,ts in [('M',[110,175,235,285]),('I',[289,344,370,393])]:
    d=np.load(out/(k+'-road.npz'))
    panels=[]
    for t in ts:
        i=list(d['frames']).index(t*30)
        a=d['views'][i]
        if k=='M':a=cv2.resize(a[150:290,120:300],(360,280))
        else:a=cv2.resize(a,(400,300))
        for y in range(0,len(a),40):
            for x in range(0,a.shape[1],40):cv2.circle(a,(x,y),1,(0,255,255),-1)
        panels.append(a)
    cv2.imwrite(str(out/(k+'-raw.jpg')),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
