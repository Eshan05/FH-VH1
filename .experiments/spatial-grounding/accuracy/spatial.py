from collect import root,clips
from reference import picks,offset
from blind import turns,lanes,halves,queues,negatives
from junction_transfer import alignment
from network_links import bind,inputs,branch_offsets,REPLAY
from network_motion import attach_motion
from network_sections import attach_sections,geometry
from network_groups import eligibility,groups
from approach_views import S,T,transform
from playback_checks import matrices
from road_metrics import subsection
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment

run=root/"run"
ref=pd.read_csv(REPLAY)
votes=branch_offsets(inputs())
mats={f:S@T@h for f,h in alignment(run).items()}
def plate(f,t):
    return transform(np.linalg.inv(mats[f]),t)/2-[1200,0]

def evaluate():
    annotations=[]
    for start,f,r,b in picks():
        for i,c,box,letter in b:
            if r=="L":letter=halves.get(f,{}).get(i,"-")
            if letter not in "mo" or f in lanes:continue
            x,y=np.array(box).reshape(2,2).mean(0)+offset(r)-np.array([1200,0])
            annotations.append((f,x,y,letter,"road_side" if r=="L" else "lane"))
    for f,v in lanes.items():
        annotations.extend((f,x,y,label,"lane") for x,y,label in v)
    marks=pd.DataFrame(annotations,columns=["frame","u","v","picked","basis"])
    parts=[];events=[];qframes=[]
    for clip in clips:
        t=pd.read_csv(run/f"input-{clip}.csv")
        t=t[~t.class_name.isin(["person","bicycle"])].copy()
        t["stage"]=""
        k,j,roads=bind(t,votes,ref)
        attach_motion(k,j,ref)
        attach_sections(k)
        k["same_1m"]=k["same_2m"]=""
        eligibility(k)
        q=groups(k)
        qframes.extend(q.source_frame.tolist())
        for r in j.itertuples():
            family=k[k.piece.eq(r.piece)].class_name.mode().iloc[0]
            events.append((clip,r.track_id,family,r.origin+" > "+r.destination,r.first,r.last))
        for f,g in marks[marks.frame.isin(clips[clip])].groupby("frame"):
            z=k[k.source_frame.eq(f)].reset_index(drop=True)
            coords=plate(f,z[["x","y"]].values)
            dist=np.linalg.norm(g[["u","v"]].values[:,None,:]-coords[None,:,:],axis=-1)
            pairs=dict(zip(*linear_sum_assignment(np.where(dist<=12,dist,1e5))))
            for i,a in enumerate(g.itertuples()):
                p=pairs.get(i)
                m=z.iloc[p] if p is not None and dist[i,p]<=12 else None
                result=m[a.basis] if m is not None else ""
                parts.append((f,a.u,a.v,a.basis,a.picked,result[:1],m.track_id if m is not None else None,
                              "missing" if m is None else "withheld" if not result else "agree" if result[0]==a.picked else "wrong"))
    labels=pd.DataFrame(parts,columns="frame x y basis picked reported id status".split())
    print(labels.groupby(["basis","status"]).size())
    labels.to_csv(root/"lateral.csv",index=False)
    paths=pd.DataFrame(events,columns="clip id family movement first last".split())
    paths.to_csv(root/"paths.csv",index=False)
    big=paths[(paths["clip"]==275)&paths.family.isin(["car","van","truck","bus"])]
    print(big.to_string(index=False))
    counts=pd.DataFrame([(name,n,(big.movement==name).sum()) for name,n in turns.items()],columns=["movement","manual","model"])
    counts["delta"]=counts.model-counts.manual
    print(counts)
    counts.to_csv(root/"turns.csv",index=False)
    print("False positives on negatives",sorted(set(negatives)&set(qframes)))
    mats.update(matrices())
    mixed=pd.read_csv(root.parent/"network-pass/330/map/queues.csv")
    results=[]
    for (f,side),line in queues.items():
        ref_len=2*np.linalg.norm(np.subtract(*line))
        for kind in ["centres","visible"]:
            candidates=[]
            for g in mixed[mixed.source_frame.eq(f)&mixed.band.str.endswith("/"+side)].itertuples():
                if kind=="visible" and pd.isna(g.visible_m):continue
                left,right=(g.body_tail_m,g.body_head_m) if kind=="visible" else (g.tail_m,g.head_m)
                axis=geometry()[g.band].axis
                raw=plate(f,transform(S,subsection(axis,left,right)))
                candidates.append(2*np.linalg.norm(raw[-1]-raw[0]))
            results.append((f,side,kind,ref_len,max(candidates,default=np.nan)))
    report=pd.DataFrame(results,columns="frame side method manual_px result_px".split())
    report["abs_px"]=(report.manual_px-report.result_px).abs()
    print(report.round(1))
    report.to_csv(root/"queue-errors.csv",index=False)
if __name__=="__main__":evaluate()
