import json
import subprocess
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).parent
data = json.loads((root / "Intersection330.json").read_text())
cap = cv2.VideoCapture("artifacts/originals/Intersection_Merged.MP4")
start = json.loads((root / "Intersection330/01.json").read_text())["source"]
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
dest = root / "bus-before-after.mp4"
ff = subprocess.Popen(["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pix_fmt","bgr24",
    "-s","1280x564","-r","5000/1001","-i","pipe:0","-c:v","libx264","-crf","16",
    "-pix_fmt","yuv420p","-movflags","+faststart",str(dest)],stdin=subprocess.PIPE)
white=(250,250,250)
def text(panel,s,x,y,scale=.65,color=white):
    cv2.putText(panel,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
try:
    for f in range(1,26):
        if f>1:
            for _ in range(5): assert cap.grab()
        ok, frame=cap.read()
        assert ok
        view=frame[96:576,3150:3790]
        panels=[]
        for method,title,ids in [('base','Before  /  Original',[80,82]),('preLarge70','After  /  Bus merge',[80])]:
            panel=np.full((564,640,3),(25,22,20),np.uint8)
            panel[46:526]=view
            rows=[r for r in data[method] if r[0]==f and r[1] in ids]
            text(panel,title,16,30,.78)
            text(panel,f"{len(rows)} active ID"+("s" if len(rows)!=1 else ""),486,29)
            for _,i,_,l,t,r,b in rows:
                x,y,u,v=round(l)-3150,round(t)-50,round(r)-3150,round(b)-50
                color=(252,240,0) if i==80 else (18,175,255)
                cv2.rectangle(panel,(x,y),(u,v),color,3)
                tx,ty=(u-65,y-29) if i==80 else (x,v+1)
                cv2.rectangle(panel,(tx,ty),(tx+65,ty+28),color,-1)
                text(panel,f"#{i}",tx+8,ty+21,.63,(12,12,12))
            text(panel,f"{(start+6*(f-1))*1001/30000:.2f} s    |    Frame {f:02d}/25",16,552,.6)
            panels.append(panel)
        panels[1][:,:2]=25
        ff.stdin.write(np.hstack(panels).tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
