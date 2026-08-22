from pathlib import Path
import cv2,numpy as np,subprocess
out=Path(__file__).resolve().parent
cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1280x772","-r","10","-i","-","-threads","3","-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"complete-5x.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for key,name,count in [('M','Multi_Road',9140),('I','Intersection',11971)]:
        files=sorted((out/key).glob("*.jpg"),key=lambda p:int(p.stem))
        assert [int(p.stem) for p in files]==sorted(set(range(0,count,15))|{count-1})
        for p in files:
            t=int(p.stem)*1001/30000
            b=np.zeros((772,1280,3),np.uint8)
            b[52:]=cv2.imread(str(p))
            cv2.putText(b,f"{name}   /   {int(t//60):02}:{t%60:04.1f}     |     5x survey     |     frame {p.stem}",(20,35),0,.8,(255,255,255),2,16)
            proc.stdin.write(b.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
