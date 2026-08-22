"""Check the actual offline export against image marks and hidden direct edges."""
from queue_trial import dest,points,queues,np,pd,cv2,repo,subprocess
from network_body import bracket_edges,KEY,TO_TILE
from network_build import DEST,primary
from network_sections import geometry
from types import SimpleNamespace

folder=DEST/str(primary)/"map-offline"
q=pd.read_csv(folder/"queues.csv")
samples=pd.read_csv(folder/"samples.csv.gz")
checks=pd.read_csv(dest/"direct.csv")
obs=samples.loc[samples.queue,KEY+["piece","band"]].merge(checks,on=KEY,validate="1:1").sort_values(["piece","source_frame"])
assert len(obs)==q.vehicles.sum()
assert not q.loc[q.motion_dispute,"visible_m"].notna().any()
assert q.loc[q.estimated_m.notna(),"estimated_tail_m"].ge(0).all()
assert (q.estimated_head_m.dropna()<=q.band.map(lambda b:geometry()[b].length)[q.estimated_m.notna()]).all()
assert np.allclose(q.estimated_head_m-q.estimated_tail_m,q.estimated_m,equal_nan=True)
assert not pd.read_csv(dest/"negatives.csv").groups.any()
print(q.edge_basis.value_counts())
audit=pd.read_csv(folder/"endpoint-checks.csv").dropna(subset=["mark_px"])
print("image marks",len(audit),audit.new_px.count(),(audit.mark_px-audit.new_px).abs().mean(),"rectified pixels")
hidden=[]
for side in ["rear","front"]:
    col=side+"_m"
    for i in obs.index[obs[col].notna()]:
        # Hold one direct offset out, without seeding from previous imputations.
        series=obs[obs.piece.eq(obs.at[i,"piece"])].copy()
        series.at[i,col]=np.nan
        v=bracket_edges(series,side).at[i]
        hidden.append([obs.at[i,"source_frame"],obs.at[i,"track_id"],side,obs.at[i,col],v])
h=pd.DataFrame(hidden,columns=KEY+["side","observed","estimate"])
h["error"]=(h.observed-h.estimate).abs()
h.to_csv(dest/"hidden-edges.csv",index=False)
print("hidden",len(h),h.error.describe(percentiles=[.5,.95]))
a=audit.merge(h,on=KEY+["side"],how="inner")
print("masked image marks",a.estimate.count(),(a.estimate*TO_TILE-a.mark_px).abs().mean())
rows=[]
def endpoints(g):
    return points(SimpleNamespace(source_frame=g.source_frame,band=g.band,tail_m=g.estimated_tail_m,head_m=g.estimated_head_m))
for (f,side),line in queues.items():
    g=next(q[q.source_frame.eq(f)&q.band.str.endswith("/"+side)].sort_values("span_m",ascending=False).itertuples())
    manual=2*np.linalg.norm(np.subtract(*line))
    xy=endpoints(g)
    rows.append([f,side,manual,np.linalg.norm(np.subtract(*points(g)[[0,-1]])),np.linalg.norm(xy[0]-xy[-1]),g.edge_basis,g.test])
err=pd.DataFrame(rows,columns="frame side reference centres estimated basis motion".split())
print(err.round(1).to_string(index=False))
print("extent MAE",(err.reference-err.estimated).abs().mean())
err.to_csv(dest/"extent.csv",index=False)

cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
start=min(f for f,_ in queues)-60
cap.set(1,start)
cmd=["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1440x574","-r","15","-i","-","-pix_fmt","yuv420p","-movflags","+faststart",str(dest/"extent.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for f in range(start,max(f for f,_ in queues)+1,6):
        ok,raw=cap.read()
        assert ok
        for _ in range(5):cap.grab()
        out=np.full((574,1440,3),22,np.uint8)
        marked=any(t==f for t,_ in queues)
        for i in range(2):
            img=raw[:1040,2200:].copy()
            for (t,side),line in queues.items():
                if t==f:cv2.line(img,*((np.array(line)+[100,0])*2),(255,255,255),7,16)
            for g in q[q.source_frame.eq(f)].itertuples():
                if i and not np.isfinite(g.estimated_m):continue
                xy=np.int32((endpoints(g) if i else points(g))-[2200,0])
                c=(255,216,87) if not i else (90,230,110) if g.test=="direct" else (66,177,255)
                cv2.polylines(img,[xy],False,c,10,16)
                for p in xy[[0,-1]]:cv2.circle(img,p,13,c,-1,16)
            x=i*720
            out[55:512,x:x+720]=cv2.resize(img,(720,457),interpolation=cv2.INTER_AREA)
            cv2.putText(out,["Tracking centres","Body edges"][i]+"   /   frame "+str(f),(x+18,36),0,.8,(255,255,255),2,16)
        cv2.putText(out,"White: manual extent     Green: direct checks passed     Amber: geometry only     No line: insufficient edge evidence",(18,550),0,.66,(255,255,255),2,16)
        for _ in range(32 if marked else 4):proc.stdin.write(out.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
cap.release()
