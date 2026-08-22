from pathlib import Path
import cv2
root=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(root.parents[2]/'artifacts/originals/Intersection_Merged.MP4'))
for start in (9890,10190,10580):
    cap.set(1,start)
    for i in range(25):
        if i:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        if i in (0,12,24):
            cv2.imwrite(str(root/f'{start}_{i}.jpg'),cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA),[1,96])
cap.release()
