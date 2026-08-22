from pathlib import Path
import sys,json
import cv2
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
sys.path.insert(0,str(repo/'.experiments/ednet-tensorrt-cpp/python-packages'))
from video_intelligence import l1
out=root/'small'
out.mkdir(exist_ok=True)
net=l1.RoadUserDetector('ednet-trt',str(repo/'.experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine'),'0',1280,.05,.5,800,False)
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
for start in (10340,10580):
    cap.set(1,start)
    for f in range(start,start+150,6):
        if f!=start:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        path=out/f'{f}.json'
        if path.exists():continue
        data=[]
        cv2.imwrite(str(out/f'{f}.jpg'),im[-960:,:1280])
        for x,size in [(0,1280),(0,960),(0,640),(480,640)]:
            tile=cv2.resize(im[-size:,x:x+size],(1280,1280))
            d=net._infer(tile)
            for box,score,c in zip(d.boxes,d.scores,d.classes):
                xy=box*size/1280+[x,2160-size,x,2160-size]
                data.append([x,size,net.names[int(c)],float(score),*xy.tolist()])
        path.write_text(json.dumps(data))
        if f in (10400,10640):print(f,flush=True)
cap.release()
