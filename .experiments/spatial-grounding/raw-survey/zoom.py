from pathlib import Path
import cv2,numpy as np
out=Path(__file__).resolve().parent
c=cv2.VideoCapture("artifacts/originals/Multi_Road_Merged.MP4")
z=[]
for t in (0,30,85,108,142,160,185,220,300):
 c.set(1,round(t*c.get(5)))
 b=c.read()[1][435:735,2480:2980].copy()
 cv2.putText(b,str(t),(12,26),0,.7,(0,255,255),2)
 z.append(b)
cv2.imwrite(str(out/"zoom.jpg"),np.vstack([np.hstack(z[i:i+3]) for i in range(0,9,3)]))
