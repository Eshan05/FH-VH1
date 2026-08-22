import cv2,numpy as np,pandas as pd,subprocess
from pathlib import Path
out=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(out.parents[2]/'artifacts/originals/Intersection_Merged.MP4'))
d=pd.read_csv(out/'tracks.csv',low_memory=False)
d=d[d.state.isin(['corridor','junction','branch'])]
colors={'small':(210,232,60),'medium':(55,199,251),'large':(168,81,255),'unknown':(210,210,210)}
ink=(25,20,16)
def text(a,x,y,s,c=(240,240,240)):
    cv2.putText(a,s,(x,y),0,.8,c,2,16)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x768','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'size.mp4')],stdin=subprocess.PIPE)
try:
    for start in [9890,10580]:
        cap.set(1,start)
        for i in range(25):
            if i:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            f=start+6*i
            a=np.full((768,1600,3),ink,np.uint8)
            a[64:704,:1280]=cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA)[40:680]
            v=a[64:704,:1280]
            g=d[d.source_frame==f]
            for p in g.itertuples():
                pos=round(p.center_x/3),round(p.center_y/3)-40
                hollow=p.basis=='type only'
                cv2.circle(v,pos,9,ink,5 if hollow else -1,16)
                cv2.circle(v,pos,8,colors[p.size],2 if hollow else -1,16)
            text(a,25,42,'BANER ROAD    /    Relative vehicle size')
            text(a,1308,42,f'{f*1001/30000:.1f} seconds')
            text(a,1308,150,'On road now')
            for j,(key,c) in enumerate(colors.items()):
                text(a,1308,230+j*66,key.title(),c)
                text(a,1520,230+j*66,str(sum(g['size']==key)),c)
            text(a,1308,545,'Hollow markers')
            text(a,1308,587,'use type only')
            text(a,25,746,'Relative to typical car span    /    Road network only    /    Not a unique vehicle count')
            ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
