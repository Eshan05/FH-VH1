import numpy as np
import cv2

def find_edge(root,gx,split,divider):
    a=cv2.imread(str(root/'paint-strip.png'),0).astype(float)
    ridge=a-np.maximum(np.roll(a,5,0),np.roll(a,-5,0))
    # Search one lane width outside the dashed split. Give each section one vote.
    y,x=np.where((ridge>12)&(a>128))
    s,t=180+x/2,y/2-30
    near=np.abs(t-np.interp(s,gx,2*split-divider))<6
    anchors=[]
    for start in range(180,780,40):
        m=near&(s>=start)&(s<start+40)
        if len(np.unique(x[m]))>=12:
            anchors.append([np.median(s[m]),np.median(t[m])])
    pts=np.array(anchors)
    if len(pts)<5:raise ValueError('Weak boundary evidence')
    fit=np.polyfit(*pts.T,2)
    pts=pts[np.abs(pts[:,1]-np.polyval(fit,pts[:,0]))<2]
    if len(pts)<5 or np.ptp(pts[:,0])<350:raise ValueError('Insufficient road edge extent')
    print('edge',pts.tolist())
    return np.polyval(np.polyfit(*pts.T,2),gx)
