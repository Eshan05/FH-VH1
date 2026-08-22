from pathlib import Path
import cv2,numpy as np
out=Path(__file__).resolve().parent
c=cv2.VideoCapture("artifacts/originals/Multi_Road_Merged.MP4")
z=[]
for t in (0,3,6,9,42,58,68,78,143,148,153,158,190,195,200,205,222,225,228,231,288,292,298,304):
 c.set(1,round(t*c.get(5)))
 b=c.read()[1][510:678,2660:2840].copy()
 cv2.putText(b,str(t),(1,16),0,.45,(0,255,255),1)
 z.append(b)
cv2.imwrite(str(out/"fine.jpg"),np.vstack([np.hstack(z[i:i+4]) for i in range(0,len(z),4)]))
