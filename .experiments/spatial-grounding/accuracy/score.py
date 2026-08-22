"""Independent crop detection (IoU .50) and sparse MOT via upstream TrackEval."""
from collections import defaultdict,Counter
import json,hashlib,sys
from collect import root,clips
from reference import inside,offset,picks
from blind import motion
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from approach_views import images,repo,FPS
from video_intelligence import l1
sys.path.insert(0,str(root/"vendor"))
from trackeval.metrics import HOTA,Identity,CLEAR

run=root/"run"
assert hashlib.sha256((root/"blind.py").read_bytes()).hexdigest()=="e22e379baf8d3dac71fa7df25da60502b06a305b130937f05b30c71864f01dc6"
names=l1.EDNET_CANONICAL_NAMES
def tracker_boxes(samples=picks):
    cfg=json.loads((repo/"artifacts/pybench/trtIntersection120/summary.json").read_bytes())["config"]
    table=pd.read_csv(run/"tracks.csv")
    out={}
    for clip,seq in clips.items():
        frames=[f for _,f,_,_ in samples() if f in seq]
        if not frames:continue
        tracker=l1.make_tracker(cfg["tracker"],cfg["track_high_confidence"],cfg["confidence"],cfg["track_buffer"],cfg["device"])
        classes,ids=defaultdict(Counter),{}
        for f,img in images([f for f in seq if f<=max(frames)]):
            a=np.load(run/f"{f}.npy")
            d=l1.DetectionSet(a[:,:4].astype("float32"),a[:,4].astype("float32"),a[:,5].astype("int32"))
            tracks=l1.compact_track_ids(l1.smooth_track_classes(l1.update_tracker(tracker,d,img,names),classes),ids)
            if f not in frames:continue
            t=np.array([[r.x1,r.y1,r.x2,r.y2,r.track_id,r.class_id] for r in tracks])
            before=table[table.source_frame==f].set_index("track_id")
            assert set(t[:,4])==set(before.index)
            np.testing.assert_allclose((t[:,:2]+t[:,2:4])/2,before.loc[t[:,4],["x","y"]],atol=.01)
            out[f]=t
    return out

def cut(a,r):
    a=a.astype(float)
    a[:,:4]=a[:,:4]/2-np.tile(offset(r),2)
    x,y=(a[:,:2]+a[:,2:4]).T/2
    return a[inside(r,x,y)&(a[:,5]>=2)]

def iou(a,b):
    wh=lambda z: np.maximum(z,0).prod(axis=-1)
    overlap=wh(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    return overlap/(wh(a[:,2:]-a[:,:2])[:,None]+wh(b[:,2:]-b[:,:2])[None,:]-overlap)

def pairs(sim,limit=.5):
    valid=sim>=limit
    a,b=linear_sum_assignment(-(valid*(100+sim)))
    return [(i,j) for i,j in zip(a,b) if valid[i,j]]

def l4_boxes(pred):
    # Recover original observation boxes by exact centre, never by a manual pick.
    from junction_transfer import alignment
    from approach_views import S,T,transform
    mats=alignment(run)
    result={}
    for clip,seq in clips.items():
        src=pd.read_csv(run/f"input-{clip}.csv")
        for f in set(seq)&set(pred):
            raw=np.load(run/f"{f}.npy")
            raw=raw[raw[:,5]==3]
            q=src[(src.source_frame==f)&(src.track_id>=10000)]
            riders=[]
            if len(q):
                xy=transform(np.linalg.inv(S@T@mats[f]),q[["x","y"]].values)
                dist=np.linalg.norm(xy[:,None,:]-(raw[:,:2]+raw[:,2:4])[None,:,:]/2,axis=2)
                assert ((dist<.02).sum(1)==1).all()
                riders=raw[dist.argmin(1)].copy()
                riders[:,4]=q.track_id.values
            a=pred[f][pred[f][:,5]!=3]
            result[f]=np.vstack([a,riders]) if len(riders) else a
    return result

def evaluate(pred,prefix="",samples=picks,dest=root):
    cases=defaultdict(list)
    logs=[]; speeds=defaultdict(list)
    for start,f,r,gt in samples():
        g=np.asarray([p[2] for p in gt])
        d=cut(np.load(run/f"{f}.npy"),r)
        tr=cut(pred[f],r)
        sim=iou(g,d[:,:4])
        same=np.array([c for _,c,_,_ in gt])[:,None]==np.array([names[int(c)] for c in d[:,5]])[None,:]
        matched=pairs(sim*same)
        for i,(tag,c,box,_) in enumerate(gt):
            j=next((v for u,v in matched if u==i),None)
            logs.append((start,f,r,c,"hit" if j is not None else "miss",tag,*box))
        for j,row in enumerate(d):
            if not any(v==j for u,v in matched):logs.append((start,f,r,names[int(row[5])],"extra",-1,*row[:4]))
        s=iou(g,tr[:,:4])
        cases[start].append(([p[0] for p in gt],tr[:,4].astype(int),s))
        for i,j in pairs(s):
            key=start,gt[i][0]
            if key in motion:
                speeds[key].append((f,tr[j,4],(g[i,:2]+g[i,2:])/2,(tr[j,:2]+tr[j,2:4])/2))
    det=pd.DataFrame(logs,columns="start frame region label result tag x1 y1 x2 y2".split())
    if not prefix:det.to_csv(dest/"detections.csv",index=False)
    metrics=[HOTA(),Identity({"PRINT_CONFIG":False}),CLEAR({"PRINT_CONFIG":False})]
    scores={m:{} for m in metrics}
    for start,rows in cases.items():
        data=dict(num_timesteps=len(rows),similarity_scores=[r[2] for r in rows])
        for i,role in enumerate(["gt","tracker"]):
            ids=sorted(set(int(x) for z in rows for x in z[i]))
            data[role+"_ids"]=[np.array([ids.index(x) for x in z[i]],dtype=int) for z in rows]
            data["num_"+role+"_ids"]=len(ids)
            data["num_"+role+"_dets"]=sum(len(z[i]) for z in rows)
        for m in metrics:scores[m][start]=m.eval_sequence(data)
    summary=[]
    for start in [*cases,"new","all"]:
        def value(m):
            q=scores[m]
            if start in q:return q[start]
            return m.combine_sequences({k:v for k,v in q.items() if start=="all" or k!=5700})
        h,i,c=map(value,metrics)
        summary.append([start,h["HOTA"].mean(),i["IDF1"],c["IDSW"],c["CLR_TP"],c["CLR_FP"],c["CLR_FN"]])
    mot=pd.DataFrame(summary,columns="start HOTA IDF1 switches tp fp fn".split())
    mot.to_csv(dest/(prefix+"tracking.csv"),index=False)
    print(mot.to_string(index=False))
    counts=det[det.start!=5700].groupby(["label","result"]).size().unstack(fill_value=0)
    counts=counts.reindex(columns=["extra","hit","miss"],fill_value=0)
    counts["precision"]=counts.hit/(counts.hit+counts.extra)
    counts["recall"]=counts.hit/(counts.hit+counts.miss)
    if not prefix:
        print(counts)
        counts.to_csv(dest/"classes.csv")
    records=[]
    for key in motion:
        seq=speeds[key]
        if len(seq)!=3 or len(set(v[1] for v in seq))!=1:continue
        v=[np.linalg.norm(seq[-1][k]-seq[0][k])*2*FPS/(seq[-1][0]-seq[0][0]) for k in [2,3]]
        records.append([*key,*v,abs(v[0]-v[1])])
    proxy=pd.DataFrame(records,columns="start tag picked_px_s tracked_px_s abs_px_s".split())
    if records:
        proxy.to_csv(dest/(prefix+"motion.csv"),index=False)
        print(proxy)

if __name__=="__main__":
    import torch
    torch.set_num_threads(2)
    pred=tracker_boxes()
    evaluate(pred)
    evaluate(l4_boxes(pred),"l4-")
