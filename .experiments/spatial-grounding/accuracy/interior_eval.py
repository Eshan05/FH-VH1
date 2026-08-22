"""Development-only: manually selected visible slow lines, not independent standstill labels."""
from queue_trial import dest,points,np,pd,root
from network_build import DEST,primary
from continuity_source import clips
from approach_views import transform
from scipy.optimize import linear_sum_assignment
import json
c=next(clips("main"))
folder=DEST/str(primary)/"map"
raw=pd.read_csv(c.folder/"tracks.csv")
offline=pd.read_csv(folder/"samples.csv.gz",low_memory=False)
marks=json.loads((root/"interior_marks.json").read_text())
# Correct a repeated manual pick shared with the outer line. Keep raw marks intact.
marks["11804"]["median"].remove([343,121])
rows=[]
for name in ["bounded-0","bounded-1","bounded-2","queues"]:
    q=pd.read_csv(folder/(name+".csv"))
    for frame,lanes in marks.items():
        f=int(frame)
        assert f-60>=min(c.frames) and f+60<=max(c.frames)
        for side,centres in lanes.items():
            ref=np.array(centres)/.3+[2240,0]
            g=q[q.source_frame.eq(f)&q.band.eq("NW-E/paint1/"+side)]
            front=rear=length=np.nan
            hit=pred=0
            if len(g):
                z=g.nlargest(1,"span_m").iloc[0]
                xy=points(z)[[0,-1]][::-1]
                front,rear=np.linalg.norm(xy-ref[[0,-1]],axis=1)
                length=abs(np.linalg.norm(xy[0]-xy[1])-np.linalg.norm(ref[0]-ref[-1]))
                ids=list(map(int,z.ids.split()))
                t=offline if name=="queues" else raw
                p=t[t.source_frame.eq(f)&t.track_id.isin(ids)][["x","y"]].values
                if name=="queues":p=transform(np.linalg.inv(c.matrix(f)),p)
                dist=np.linalg.norm(p[:,None]-ref[None,:],axis=2)
                # Half a typical car width at this crop scale; no ID equivalence across feeds.
                ii,jj=linear_sum_assignment(np.where(dist<=40,dist,1e5))
                hit=int((dist[ii,jj]<=40).sum())
                pred=len(p)
            rows.append([name,f,side,len(g),len(ref),pred,hit,front,rear,length])
df=pd.DataFrame(rows,columns="mode frame side groups manual predicted matched front rear length".split())
df.to_csv(dest/"interior-reviewed.csv",index=False)
print(df[df.groupby(["frame","side"]).length.transform("count").eq(4)].groupby("mode").length.mean())
for name,g in df.groupby("mode"):
    print(name,"covered",g.length.count(),"split",g.groups.gt(1).sum(),g[["manual","predicted","matched"]].sum().tolist(),g[["front","rear","length"]].mean().round().tolist())
print(df.pivot(index=["frame","side"],columns="mode",values="groups"))
