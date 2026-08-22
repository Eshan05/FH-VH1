from pathlib import Path
import numpy as np,pandas as pd,cv2,subprocess
root=Path(__file__).resolve().parent
out=root/'class-flow'
cap=cv2.VideoCapture(str(root.parents[1]/'artifacts/originals/Intersection_Merged.MP4'))
d=pd.read_csv(out/'tracks.csv')
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1200x580','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'labels.mp4')],stdin=subprocess.PIPE)
def text(a,s,x,y,color=(242,242,242)):
    cv2.putText(a,s,(x,y),0,.83,color,2,16)
try:
    for start,ids in [(9980,[136,121]),(10250,[121,256]),(10640,[328,367])]:
        cap.set(1,start)
        for i in range(25):
            if i:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            f=start+6*i
            a=np.full((580,1200,3),(25,20,16),np.uint8)
            for j,tid in enumerate(ids):
                g=d[d.track_id==tid]
                b=g[g.source_frame==f]
                x=j*600
                text(a,f'Track {tid}     /     {f*1001/30000:.1f} s',x+22,40)
                cx,cy=[round(np.interp(f,g.source_frame,g[col])) for col in ['center_x','center_y']]
                left=min(3540,max(0,cx-150))
                top=min(1960,max(0,cy-100))
                a[60:460,x:x+600]=cv2.resize(im[top:top+200,left:left+300],(600,400))
                if b.empty:
                    text(a,'No observation',x+22,507)
                    continue
                p=b.iloc[0]
                text(a,'Original:  '+p.class_raw,x+22,503,(45,194,255))
                text(a,'Track:      '+p.class_name,x+22,551,(204,233,62) if p.class_status=='resolved' else (215,188,244))
            a[60:460,598:602]=0
            ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
