import cv2,numpy as np
from pathlib import Path
out=Path(__file__).parent
for key,name,times in [('M','Multi_Road',[0,100,130,152,165,189,215,255,300]),('I','Intersection',[282,296,304,312,321,329])]:
 c=cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
 a=[]
 for t in times:
    c.set(1,t*30)
    im=c.read()[1]
    if key=="M":
        b=im[500:690,2640:2840].copy()
        cv2.imwrite(str(out/f"m{t}.jpg"),im[320:960,2400:3040])
        for x in range(0,200,20):
            for y in range(0,190,20):cv2.circle(b,(x,y),1,(0,255,255),-1)
        b=cv2.resize(b,None,fx=2,fy=2)
    else:
        b=cv2.resize(im[:1080,2240:],(480,324))
        for x in range(0,480,50):
            for y in range(0,324,50):cv2.circle(b,(x,y),1,(0,255,255),-1)
    cv2.putText(b,str(t),(0,24),0,.7,(0,255,255),2)
    a.append(b)
 cv2.imwrite(str(out/(key+".jpg")),np.vstack([np.hstack(a[i:i+3]) for i in range(0,len(a),3)]))
