from queue_trial import dest,points,queues,negatives,np,pd,cv2,repo,subprocess
from network_bounded import inputs,replay,table,FPS,stride
from network_waiting import Waiting
from continuity_source import clips,Clip
from junction_transfer import alignment
from collect import root,clips as windows
from network_export import DEST,primary
from scipy.optimize import linear_sum_assignment
import json

def run(feed):
    s=Waiting(1)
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
        assert all(z[f]==result[f] for f,_,_ in prefix[:-4])
extra=root/"run"
mats=alignment(extra)
control={}
for i,seq in windows.items():
    control.update(run(inputs(Clip(i,extra,seq,mats)))[0])
print("negative groups",[(f,len(control[f])) for f in negatives])
pd.DataFrame(events,columns="frame episode phase band tail head ids".split()).to_csv(dest/"episodes.csv",index=False)
new=table(result)
new.to_csv(dest/"waiting.csv",index=False)
base=pd.read_csv(DEST/str(primary)/"map/bounded-1.csv")
raw=pd.read_csv(c.folder/"tracks.csv")
marks=json.loads((root/"temporal-marks.json").read_text())
scores=[]
for name,q in [("snapshot",base),("waiting",new)]:
    print(name,q.groupby("band").size())
    for frame,centres in marks.items():
        f=int(frame)
        ref=np.array(centres)/.3+[2240,0]
        g=q[q.source_frame.eq(f)&q.band.eq("NW-E/paint1/outer")]
        hit=pred=0
        front=rear=length=np.nan
        if len(g):
            r=g.loc[(g.head_m-g.tail_m).idxmax()]
            ids=list(map(int,r.ids.split()))
            t=raw[raw.source_frame.eq(f)&raw.track_id.isin(ids)&raw.class_name.isin(["car","van","bus","truck"])]
            p=t[["x","y"]].values
            dist=np.linalg.norm(p[:,None]-ref[None,:],axis=2)
            ii,jj=linear_sum_assignment(np.where(dist<=40,dist,1e5))
            hit=int((dist[ii,jj]<=40).sum())
            pred=len(p)
            xy=points(r)[[0,-1]][::-1]
            front,rear=np.linalg.norm(xy-ref[[0,-1]],axis=1)
            length=abs(np.linalg.norm(xy[0]-xy[1])-np.linalg.norm(ref[0]-ref[-1]))
        scores.append([name,f,len(g),len(ref),pred,hit,front,rear,length])
df=pd.DataFrame(scores,columns="mode frame groups marked predicted hit front rear length".split())
df.to_csv(dest/"waiting-audit.csv",index=False)
print(df.round(1).to_string(index=False))

