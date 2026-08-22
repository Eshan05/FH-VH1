from queue_trial import dest,points,queues,np,pd,cv2,repo,subprocess
from network_build import DEST,primary
folder=DEST/str(primary)/"map"
tables=[pd.read_csv(folder/f"bounded-{n}.csv") for n in range(3)]+[pd.read_csv(folder/"queues.csv")]
labels=["Causal","1 s","2 s","Offline"]
rows=[]
for name,q in zip(labels,tables):
    for (f,side),line in queues.items():
        # Original marks stored with the upstream endpoint first.
        truth=(np.array(line)+[1200,0])*2
        g=q[q.source_frame.eq(f)&q.band.str.endswith("/"+side)]
        xy=max((points(r)[[0,-1]] for r in g.itertuples()),key=lambda p:np.linalg.norm(p[0]-p[1]))
        if np.linalg.norm(truth[0]-xy[0])>np.linalg.norm(truth[0]-xy[1]):xy=xy[::-1]
        rows.append([name,f,side,len(g),*np.linalg.norm(xy-truth,axis=1),abs(np.linalg.norm(xy[0]-xy[1])-np.linalg.norm(truth[0]-truth[1]))])
df=pd.DataFrame(rows,columns="mode frame side groups left_px right_px error_px".split())
df.to_csv(dest/"eof-only.csv",index=False)
print(df.groupby("mode").mean(numeric_only=True),flush=True)
cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
cmd=["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1536x936","-r","10","-i","-","-threads","3","-pix_fmt","yuv420p","-movflags","+faststart",str(dest/"intersection.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for start,end,zoom in [(10004,10100,False),(10460,10646,False),(10706,10970,False),(11186,11402,False),(11840,11966,False),(11840,11966,True)]:
        cap.set(1,start)
        for f in range(start,end+1,6):
            ok,a=cap.read()
            assert ok
            for _ in range(5):cap.grab()
            out=np.full((936,1536,3),22,np.uint8)
            crop=a[:1080,1920:] if zoom else a
            small=cv2.resize(crop,(768,432),interpolation=cv2.INTER_AREA)
            def project(p):
                return np.int32((p-([1920,0] if zoom else [0,0]))*(.4 if zoom else .2))
            for i,q in enumerate(tables):
                b=small.copy()
                for (t,side),line in queues.items():
                    if t==f:cv2.line(b,*project((np.array(line)+[1200,0])*2),(255,255,255),3,16)
                for g in q[q.source_frame.eq(f)].itertuples():
                    xy=project(points(g))
                    cv2.polylines(b,[xy],False,(130,245,75),3,16)
                    for p in xy[[0,-1]]:cv2.circle(b,p,4,(130,245,75),-1)
                x=i%2*768;y=i//2*468
                out[y+36:y+468,x:x+768]=b
                cv2.putText(out,labels[i]+f"   /   {f}   /   centre spans"+("   /   EOF" if f+54>11966 else ""),(x+14,y+25),0,.64,(245,245,245),1,16)
            for _ in range(16 if (f,"outer") in queues else 1):proc.stdin.write(out.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
