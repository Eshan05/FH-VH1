from pathlib import Path
import numpy as np,cv2,subprocess,json
out=Path(__file__).resolve().parent
cv2.setNumThreads(2)
shots=json.loads((out/"shots.json").read_text())
cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1280x800","-r","15","-i","-","-threads","3","-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"survey.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for key,start,duration,x,y,w,title in shots:
        name="Intersection" if key=="I" else "Multi_Road"
        c=cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
        fps=c.get(5)
        c.set(1,round(start*fps))
        for i in range(15*duration):
            ok,a=c.read()
            assert ok
            t=(c.get(1)-1)/fps
            c.grab()
            b=np.full((800,1280,3),20,np.uint8)
            b[80:]=cv2.resize(a[3*y:3*y+round(w*27/16),3*x:3*(x+w)],(1280,720))
            cv2.putText(b,title,(24,32),0,.78,(240,245,245),2,16)
            cv2.putText(b,f"{name}   /   source {int(t//60):02}:{t%60:04.1f}   /   raw crop",(24,64),0,.61,(160,230,210),1,16)
            proc.stdin.write(b.tobytes())
        c.release()
    proc.stdin.close()
    assert proc.wait()==0
