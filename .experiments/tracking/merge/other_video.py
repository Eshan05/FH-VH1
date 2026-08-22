import json, subprocess
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).parent
cases = [
    ("Motorcycle", "Intersection120", 24, 40, 2807, 270, (127,173), (127,175)),
    ("White car", "Intersection330", 4, 20, 2020, 487, (45,185), (45,186)),
    ("Truck", "Multi_Road120", 12, 25, 1428, 515, (83,), (274,)),
]
ff = subprocess.Popen(["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pix_fmt","bgr24",
    "-s","1280x550","-r","2500/1001","-i","pipe:0","-c:v","libx264","-crf","16",
    "-pix_fmt","yuv420p","-movflags","+faststart",str(root/"other-vehicles.mp4")],stdin=subprocess.PIPE)
def label(p,s,x,y,c=(245,245,245)):
    cv2.putText(p,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.77,c,2,cv2.LINE_AA)
try:
    for name,key,first,last,x,y,left,right in cases:
        d=json.loads((root/(key+".json")).read_text())
        start=json.loads((root/key/"01.json").read_text())["source"]
        cap=cv2.VideoCapture("artifacts/originals/"+key[:-3]+"_Merged.MP4")
        cap.set(cv2.CAP_PROP_POS_FRAMES,start+6*(first-1))
        for f in range(first,last+1):
            if f>first:
                for _ in range(5): assert cap.grab()
            ok,img=cap.read()
            assert ok
            crop=cv2.resize(img[y:y+180,x:x+256],(640,450))
            panels=[]
            for method,title,ids in [("base","Original",left),("all60","All-class merge",right)]:
                p=np.full((550,640,3),(26,21,17),np.uint8)
                v=p[50:500]
                v[:]=crop
                label(p,title,16,34)
                label(p,name,436,34)
                rows=[r for r in d[method] if r[0]==f and r[1] in ids]
                assert len(rows)<=1
                status="No track"
                color=(85,90,255)
                for _,i,_,l,t,r,b in rows:
                    color=(245,231,50) if i==ids[0] else (60,190,255)
                    status=f"ID {i}"
                    cv2.rectangle(v,(round((l-x)*2.5),round((t-y)*2.5)),(round((r-x)*2.5),round((b-y)*2.5)),color,3)
                label(p,status,16,534,color)
                label(p,f"{(start+6*(f-1))*1001/30000:.2f} s    |    Frame {f}    |    0.5x",207,534)
                p[:,:2]=15
                panels.append(p)
            ff.stdin.write(np.hstack(panels).tobytes())
        cap.release()
finally:
    ff.stdin.close()
    assert ff.wait()==0
