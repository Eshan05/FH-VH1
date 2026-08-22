from queue_trial import dest,points,np,pd,cv2,repo,subprocess
from types import SimpleNamespace
from network_build import DEST,primary
from network_export import measure,read
src=DEST/str(primary)
k,_=read(src)
guarded,*_=measure(k,primary,src,offline_checks=pd.read_csv(dest/"direct.csv"))
guarded.to_csv(dest/"guarded.csv",index=False)
tables=[pd.read_csv(src/"map-offline"/"queues.csv"),guarded]
windows=[(9908,10106),(10460,10646),(10706,10970),(11186,11402)]
cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
rows=[]
with subprocess.Popen(["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1280x502","-r","10","-i","-","-pix_fmt","yuv420p","-movflags","+faststart",str(dest/"guarded-transfer.mp4")],stdin=subprocess.PIPE) as proc:
 for i,(start,end) in enumerate(windows,1):
    cap.set(1,start)
    for j,q in enumerate(tables):
        g=q[q.source_frame.between(start,end)]
        ids=set(int(x) for ids in g.ids for x in ids.split())
        rows.append([i,start,end,j,len(g),g.visible_m.count(),g.motion_dispute.sum(),len(ids)])
    for f in range(start,end+1,6):
        ok,a=cap.read()
        assert ok
        for _ in range(5):cap.grab()
        out=np.full((502,1280,3),22,np.uint8)
        for j,q in enumerate(tables):
            b=a[:1080,2240:].copy()
            for g in q[q.source_frame.eq(f)].itertuples():
                lo,hi=g.body_tail_m,g.body_head_m
                color=(110,245,90)
                if pd.isna(lo):
                    if pd.notna(g.estimated_m):
                        lo,hi=g.estimated_tail_m,g.estimated_head_m
                        color=(60,185,255)
                    else:
                        lo,hi=g.tail_m,g.head_m
                        color=(255,200,60)
                p=points(SimpleNamespace(band=g.band,source_frame=f,tail_m=lo,head_m=hi))
                xy=np.int32(p-[2240,0])
                cv2.polylines(b,[xy],False,color,9,16)
                for t in xy[[0,-1]]:cv2.circle(b,t,13,color,-1)
            out[36:468,640*j:640*j+640]=cv2.resize(b,(640,432))
            cv2.putText(out,["Original offline","Guarded offline"][j]+f"    /    window {i}    /    frame {f}",(640*j+12,24),0,.6,(245,245,245),1,16)
        cv2.putText(out,"Green: supported ends      Amber: geometry only      Blue: centres only      /      Half speed",(14,492),0,.6,(255,255,255),1,16)
        proc.stdin.write(out.tobytes())
 proc.stdin.close()
 assert proc.wait()==0
df=pd.DataFrame(rows,columns="window start end offline groups supported disputed ids".split())
df.to_csv(dest/"guarded-transfer.csv",index=False)
print(df.to_string(index=False))
print(df.groupby("offline").sum())
