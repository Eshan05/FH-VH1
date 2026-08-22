from pathlib import Path
import cv2,numpy as np,pandas as pd,subprocess
root=Path(__file__).resolve().parent
repo=root.parents[1]
out=root/'bus-flow'
d=pd.read_csv(repo/'artifacts/l3/approach30/kinematics.csv')
a=d[d.kinematics_valid&d.track_id.isin([80,82,278])]
b=pd.read_csv(out/'merged.csv')
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1440x640','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'bus.mp4')],stdin=subprocess.PIPE)
try:
    for start in [9890,10640]:
        cap.set(1,start)
        for i in range(25):
            if i:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            f=start+i*6
            view=np.full((640,1440,3),(23,19,16),np.uint8)
            x,y=(3120,98) if start==9890 else (2430,515)
            for j,data in enumerate([a,b]):
                v=view[64:584,j*720:j*720+720]
                v[:]=im[y:y+520,x:x+720]
                sub=data[data.source_frame==f]
                c=(203,246,65) if j else (50,195,255)
                for n,p in enumerate(sub.itertuples()):
                    cv2.rectangle(v,(round(p.x1)-x,round(p.y1)-y),(round(p.x2)-x,round(p.y2)-y),c if not n else (255,139,237),3,16)
                ids=' + '.join('#'+str(i) for i in sub.track_id) or 'No track'
                cv2.putText(view,['Original','Consolidated'][j]+ '    /    '+ids,(720*j+20,42),0,.84,c,2,16)
            view[64:584,718:722]=23
            cv2.putText(view,f'Baner Road     /     {f*1001/30000:.1f} s     /     Frame {f}',(20,620),0,.74,(240,240,240),2,16)
            ff.stdin.write(view.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
