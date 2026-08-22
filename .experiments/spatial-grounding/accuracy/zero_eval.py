from queue_trial import dest,points,queues,negatives,np,pd,cv2,repo,subprocess
from network_bounded import inputs,replay,table,FPS,stride
from causal_motion import CausalLine
from continuity_source import clips,Clip
from junction_transfer import alignment
from collect import root,clips as windows
from network_export import DEST,primary
from scipy.optimize import linear_sum_assignment
import json

def run(feed):
    s=CausalLine()
    out={}
    for sample in feed:
        row=s.push(*sample)
        if row:out[row[0]]=row[1]
    while s.pending:
        f,rows=s.emit()
        out[f]=rows
    return out,s.events

c=next(clips("main"))
feed=inputs(c)
result,events=run(feed)
for cut in (95,240,330):
    prefix=feed[:cut]
    for trial in [prefix,prefix+[(f,a.iloc[:0],m) for f,a,m in feed[cut:]]]:
        z,_=run(trial)
        assert all(z[f]==result[f] for f,_,_ in prefix)
extra=root/"run"
mats=alignment(extra)
control={}
for i,seq in windows.items():
    control.update(run(inputs(Clip(i,extra,seq,mats)))[0])
print("negative groups",[(f,len(control[f])) for f in negatives])
pd.DataFrame(events,columns="frame episode phase band tail head ids".split()).to_csv(dest/"zero-episodes.csv",index=False)
new=table(result)
new.to_csv(dest/"causal-line.csv",index=False)
base=pd.read_csv(DEST/str(primary)/"map/bounded-0.csv")
raw=pd.read_csv(c.folder/"tracks.csv")
marks=json.loads((root/"temporal-marks.json").read_text())
scores=[]
assert (new.source_frame==new.available_frame).all()
interior=json.loads((root/"interior_marks.json").read_text())
interior["11804"]["median"].remove([343,121])
cases=[(int(f),"outer",v) for f,v in marks.items()]+[(int(f),side,v) for f,d in interior.items() for side,v in d.items()]
for name,q in [("snapshot",base),("causal-line",new)]:
    print(name,q.groupby("band").size())
    for frame,side,centres in cases:
        f=int(frame)
        ref=np.array(centres)/.3+[2240,0]
        g=q[q.source_frame.eq(f)&q.band.eq("NW-E/paint1/"+side)]
        hit=pred=0
        front=rear=length=np.nan
        if len(g):
            r=g.loc[(g.head_m-g.tail_m).idxmax()]
            ids=list(map(int,r.ids.split()))
            t=raw[raw.source_frame.eq(f)&raw.track_id.isin(ids)]
            if str(f) in marks:
                t=t[t.class_name.isin(["car","van","bus","truck"])]
            p=t[["x","y"]].values
            dist=np.linalg.norm(p[:,None]-ref[None,:],axis=2)
            ii,jj=linear_sum_assignment(np.where(dist<=40,dist,1e5))
            hit=int((dist[ii,jj]<=40).sum())
            pred=len(p)
            xy=points(r)[[0,-1]][::-1]
            front,rear=np.linalg.norm(xy-ref[[0,-1]],axis=1)
            length=abs(np.linalg.norm(xy[0]-xy[1])-np.linalg.norm(ref[0]-ref[-1]))
        scores.append([name,f,side,len(g),len(ref),pred,hit,front,rear,length])
df=pd.DataFrame(scores,columns="mode frame side groups marked predicted hit front rear length".split())
df.to_csv(dest/"causal-line-audit.csv",index=False)
print(df.groupby("mode").agg({"hit":"sum","marked":"sum","predicted":"sum","length":["count","mean"]}))
print(df[df.groupby(["frame","side"]).length.transform("count")==2].groupby("mode").length.mean())


