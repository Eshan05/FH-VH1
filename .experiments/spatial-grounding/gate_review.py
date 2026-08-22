import cv2,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(root.parents[1]/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,9890)
rows=[]
for j in range(6):
    row=[]
    for i in range(25):
        if i or j:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        row.append(cv2.resize(im[1400:,610:770],(56,266),interpolation=cv2.INTER_AREA))
    rows.append(np.hstack(row))
cap.release()
cv2.imwrite('gate-all.jpg',np.vstack(rows))
