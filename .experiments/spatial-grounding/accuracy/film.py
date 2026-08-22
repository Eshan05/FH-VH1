"""Hold only annotated instants; no moving or interpolated reference boxes."""
import cv2,subprocess
import numpy as np,pandas as pd
from collect import root
from approach_views import repo,S,transform
from playback_checks import matrices
from network_sections import geometry
from road_metrics import subsection
from blind import queues
from reference import offset
cv2.setNumThreads(2)
log=pd.read_csv(root/"detections.csv")
mixed=pd.read_csv(root.parent/"network-pass/330/map/queues.csv")
cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
mats=matrices()
mint,red,gold,white=(165,232,98),(102,88,255),(40,199,255),(237,240,243)
def text(a,msg,x,y,c=white,size=.7):
    cv2.putText(a,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,2,16)
def board(img,title,f,subtitle,note):
    a=np.full((720,1280,3),(23,21,20),np.uint8)
    text(a,title,40,47,white,.89)
    text(a,"Frame "+str(f),1035,47)
    text(a,subtitle,40,86,mint,.61)
    h,w=img.shape[:2];scale=min(1200/w,522/h)
    resized=cv2.resize(img,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    h,w=resized.shape[:2];x=(1280-w)//2
    a[108:108+h,x:x+w]=resized
    text(a,note,40,680,white,.61)
    return a.tobytes()
output=root/"failure-review.mp4"
with subprocess.Popen(["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1280x720","-r","30","-i","-","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(output)],stdin=subprocess.PIPE) as proc:
    def send(pic,n):
        for _ in range(n):proc.stdin.write(pic)
    for start,g in log[log.start!=5700].groupby("start"):
        r=g.region.iloc[0]
        x,y=offset(r)
        cap.set(1,int(start))
        for f in range(int(start),int(g.frame.max())+1):
            ok,a=cap.read()
            if not ok:raise EOFError(f)
            a=a[y*2:y*2+830,x*2:x*2+(1120 if r=='L' else 1440)].copy()
            z=g[g.frame==f]
            for p in z.itertuples():
                c={"miss":red,"extra":gold,"hit":mint}[p.result]
                l,t,u,v=np.rint(np.array([p.x1,p.y1,p.x2,p.y2])*2).astype(int)
                cv2.rectangle(a,(l,t),(u,v),c,3,16)
            send(board(a,"Detection review    /    "+str(start),f,
                       "Green: matched reference     Red: missed reference     Amber: unmatched prediction",
                       "Same class, IoU >= 0.50. Red + amber may be a class or box mismatch." if len(z) else "Unlabelled source frames"),40 if len(z) else 2)
    cap.set(1,11900)
    for f in range(11900,11961):
        ok,a=cap.read()
        if not ok:raise EOFError(f)
        a=a[:1040,2200:].copy()
        for (frame,side),pts in queues.items():
            if frame==f:
                line=(np.array(pts)+[100,0])*2
                cv2.line(a,*line,mint,6,16)
                for p in line:cv2.circle(a,p,10,mint,-1)
        for g in mixed[mixed.source_frame.eq(f)].itertuples():
            supported=pd.notna(g.visible_m)
            t,h=(g.body_tail_m,g.body_head_m) if supported else (g.tail_m,g.head_m)
            xy=transform(np.linalg.inv(mats[f])@S,subsection(geometry()[g.band].axis,t,h))-[2200,0]
            cv2.polylines(a,[np.int32(xy)],False,gold if supported else red,5,16)
        marked=(f,"outer") in queues
        send(board(a,"Queue extent    /    previously seen footage",f,"Green: visual reference     Amber: model visible ends     Red: model centres only",
                   "Visual extent in pixels, not physical length. No joining separate groups."),65 if marked else 2)
    proc.stdin.close()
    if proc.wait():raise RuntimeError("Encode failed")
cap.release()
