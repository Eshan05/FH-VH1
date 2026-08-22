from pathlib import Path
import cv2,numpy as np,pandas as pd,subprocess
root=Path(__file__).resolve().parent
repo=root.parents[2]
l3=pd.read_csv(repo/'artifacts/l3/approach30/kinematics.csv')
l4=pd.read_csv(root.parent/'rider-flow/tracks.csv')
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1440x660','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'review.mp4')],stdin=subprocess.PIPE)
ink=(22,18,16)
white=(245,245,245)
gold=(50,192,255)
cyan=(219,234,47)
def label(a,x,y,msg,c=white):
    cv2.putText(a,msg,(x,y),0,.79,c,2,16)
samples=[]
try:
    for start,title in [(9890,'Overlapping IDs'),(10190,'Same ID, changing class'),(10580,'South exit')]:
        cap.set(1,start)
        for i in range(25):
            if i:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            f=start+6*i
            a=np.full((660,1440,3),ink,np.uint8)
            a[60:600,:960]=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
            frame=l4[l4.source_frame==f]
            boxes=l3[(l3.source_frame==f)&l3.track_id.isin(frame.track_id)]
            for p in frame.itertuples():
                cv2.circle(a,(round(p.center_x/4),60+round(p.center_y/4)),4,ink,-1,16)
                cv2.circle(a,(round(p.center_x/4),60+round(p.center_y/4)),3,cyan,-1,16)
            if start==9890:
                focus=boxes[boxes.track_id.isin([80,82,278])]
            elif start==10190:
                focus=boxes[boxes.track_id==121]
            else:
                x,y=np.interp(i,[0,12,24],[766,846,934]),np.interp(i,[0,12,24],[481,540,617])
                focus=boxes[np.hypot(boxes.center_x/3-x,boxes.center_y/3-y)<25]
                samples.append((i,cv2.getRectSubPix(im,(240,180),(x*3,y*3)),len(focus)))
            if start!=10580:
                route=l4[l4.track_id.isin([80,82,278] if start==9890 else [121])].groupby('source_frame')[['center_x','center_y']].mean()
                x,y=[np.interp(f,route.index,route[c])/3 for c in route.columns]
            cx,cy=np.clip(round(x*3),240,3600),np.clip(round(y*3),270,1890)
            tile=a[60:600,960:]
            tile[:]=im[cy-270:cy+270,cx-240:cx+240]
            cv2.rectangle(a,((cx-240)//4,60+(cy-270)//4),((cx+240)//4,60+(cy+270)//4),gold,2)
            for j,p in enumerate(focus.itertuples()):
                cv2.rectangle(tile,(round(p.x1)-cx+240,round(p.y1)-cy+270),(round(p.x2)-cx+240,round(p.y2)-cy+270),[gold,cyan][j%2],3)
            label(a,20,39,'L4 observations    /    Baner Road')
            label(a,980,39,title)
            label(a,20,640,f'{f*1001/30000:.1f} s     /     Frame {f}')
            label(a,980,640,'    '.join(f'{p.class_name} #{p.track_id}' for p in focus.itertuples()) or 'No nearby vehicle ID',gold)
            ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
print('nearby counts', [n for i,im,n in samples])
cv2.imwrite(str(root/'south.jpg'),np.vstack([np.hstack([cv2.resize(im,(160,120)) for i,im,n in samples[k:k+5]]) for k in range(0,25,5)]))
