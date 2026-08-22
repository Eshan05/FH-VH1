from queue_trial import dest,points,queues,negatives,np,pd,cv2,repo,subprocess
from network_bounded import inputs,replay,table,FPS,stride
from continuity_source import clips,Clip
from junction_transfer import alignment
from collect import root,clips as windows
from network_export import measure,read,DEST,primary
from types import SimpleNamespace
from time import perf_counter

feed=inputs(next(clips("main")))
extra=root/"run"
mats=alignment(extra)
controls=[inputs(Clip(i,extra,seq,mats)) for i,seq in windows.items()]
tables=[]
stats=[]
for lag in range(3):
    start=perf_counter()
    result,t=replay(feed,lag)
    elapsed=perf_counter()-start
    n=int(lag*FPS//stride)
    for stop in (95,240,330):
        prefix=feed[:stop]
        blank=[(f,d.iloc[:0],m) for f,d,m in feed[stop:]]
        expected={f:result[f] for f,_,_ in prefix[:stop-n]}
        for test in [prefix,prefix+blank]:
            z,_=replay(test,lag)
            assert all(z[f]==rows for f,rows in expected.items())
    control={}
    for sample in controls:
        control.update(replay(sample,lag)[0])
    errors=sum(bool(control[f]) for f in negatives)
    q=table(result)
    assert (q.available_frame-q.source_frame).between(0,n*stride).all()
    tables.append(q)
    q.to_csv(dest/f"lag-{lag}.csv",index=False)
    stats.append([lag,n*stride/FPS,len(q),errors,np.median(t),np.percentile(t,95),len(feed)/elapsed])

folder=DEST/str(primary)
k,_=read(folder)
checks=pd.read_csv(folder/"guarded-checks.csv")
start=perf_counter()
q,*_=measure(k,primary,folder,offline_checks=checks)
elapsed=perf_counter()-start
tables.append(q)
stats.append(["offline",np.nan,len(q),np.nan,np.nan,np.nan,len(feed)/elapsed])
labels=["Causal","1 s budget","2 s budget","Offline"]
rows=[]
for label,q in zip(labels,tables):
    for (f,side),line in queues.items():
        ref=2*np.linalg.norm(np.subtract(*line))
        g=q[q.source_frame.eq(f)&q.band.str.endswith("/"+side)]
        spans=[np.linalg.norm(np.subtract(*points(r)[[0,-1]])) for r in g.itertuples()]
        rows.append([label,f,side,ref,max(spans,default=np.nan)])
df=pd.DataFrame(rows,columns="mode frame side ref_px span_px".split())
df["error"]=(df.ref_px-df.span_px).abs()
df.to_csv(dest/"lag-errors.csv",index=False)
print(df.groupby("mode").error.agg(["count","mean"]))
report=pd.DataFrame(stats,columns="mode max_seconds snapshots false_positive median_ms p95_ms samples_per_second".split())
report.to_csv(dest/"lag-cost.csv",index=False)
print(report.round(3).to_string(index=False),flush=True)
cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
cmd=["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1280x944","-r","10","-i","-","-pix_fmt","yuv420p","-movflags","+faststart",str(dest/"lag.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for start,end in [(10460,10646),(10706,10970),(11840,11966)]:
        cap.set(1,start)
        for f in range(start,end+1,6):
            ok,a=cap.read()
            assert ok
            for _ in range(5):cap.grab()
            out=np.full((944,1280,3),22,np.uint8)
            for i,q in enumerate(tables):
                b=a[:1080,2240:].copy()
                for (t,side),line in queues.items():
                    if t==f:cv2.line(b,*((np.array(line)+[80,0])*2),(255,255,255),6,16)
                for g in q[q.source_frame.eq(f)].itertuples():
                    xy=np.int32(points(g)-[2240,0])
                    cv2.polylines(b,[xy],False,(130,245,75),10,16)
                    for p in xy[[0,-1]]:cv2.circle(b,p,13,(130,245,75),-1)
                x=i%2*640;y=i//2*472
                out[y+40:y+472,x:x+640]=cv2.resize(b,(640,432))
                cv2.putText(out,labels[i]+f"    /    frame {f}    /    centre spans",(x+12,y+27),0,.65,(245,245,245),1,16)
            for _ in range(15 if (f,"outer") in queues else 1):proc.stdin.write(out.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
