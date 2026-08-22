"""Post-score review of a count agreement that hides an unmatched turn."""
from collect import root
from approach_views import images,repo
import cv2,numpy as np,pandas as pd,subprocess
cv2.setNumThreads(2)
k=pd.read_csv(root/"run/tracks.csv")
k=k[k["clip"].eq(275)]
out=root/"crossing-gap.mp4"
ids={97:("Ambulance",(75,180,255)),20:("Car 1",(172,236,92)),238:("Car 2",(245,193,96))}
with subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1200x680","-r","30","-i","-","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(out)],stdin=subprocess.PIPE) as proc:
    for f,a in images(range(8242,8850,6)):
        pic=np.full((680,1200,3),(25,23,20),np.uint8)
        pic[65:595]=cv2.resize(a[580:1640,800:3200],(1200,530),interpolation=cv2.INTER_AREA)
        def label(t,x,y,c=(238,241,243),size=.66):
            cv2.putText(pic,t,(x,y),0,size,c,2,16)
        label("SE to NW    /    Three visible passages, two counted",22,42,size=.82)
        label("Frame "+str(f),1000,42)
        gap=False
        for i,(tid,(name,color)) in enumerate(ids.items()):
            z=k[k.track_id.eq(tid)]
            row=z[z.source_frame.eq(f)]
            if not len(row):
                if tid==97 and z.source_frame.min()<f<z.source_frame.max():
                    label("No observation",22,646,(94,85,255))
                    gap=True
                continue
            p=row.iloc[0]
            u,v=round(p.x/2-400),round(p.y/2-290)+65
            if 0<u<1200 and 65<v<595:
                cv2.circle(pic,(u,v),34,(20,20,20),5,16)
                cv2.circle(pic,(u,v),34,color,3,16)
                label(name+" #"+str(tid),22+260*i,646,color)
        if gap:label("Gap held for review",854,646,(94,85,255))
        for _ in range(30 if gap else 6):proc.stdin.write(pic.tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError("Video encode failed")
