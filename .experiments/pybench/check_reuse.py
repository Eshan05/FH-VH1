import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parents[2] / "artifacts/pybench/reuse"
def read(p):
    frames=defaultdict(list)
    with (p/"tracks.csv").open() as f:
        for r in csv.DictReader(f):
            frames[int(r["source_frame"])].append([float(r[k]) for k in
                ("x1","y1","x2","y2","class_id","track_id")])
    return {k:np.array(v) for k,v in frames.items()}

def compare(ref,trial):
    matched=changes=links=0
    distances=[]
    last={}
    for f in sorted(ref):
        a=ref[f]
        b=trial.get(f,np.empty((0,6)))
        lo=np.maximum(a[:,None,:2],b[None,:,:2])
        hi=np.minimum(a[:,None,2:4],b[None,:,2:4])
        inter=np.maximum(hi-lo,0).prod(axis=2)
        area=lambda x:np.prod(x[:,2:4]-x[:,:2],axis=1)
        iou=inter/(area(a)[:,None]+area(b)[None,:]-inter+1e-10)
        ok=(iou>=.5)&(a[:,None,4]==b[None,:,4])
        # Maximize the number of valid matches, then their summed IoU.
        i,j=linear_sum_assignment(np.where(ok,len(a)+1+iou,0),maximize=True)
        valid=ok[i,j]
        x,y=a[i[valid]],b[j[valid]]
        matched+=len(x)
        current=dict(zip(x[:,5],y[:,5]))
        for k in current.keys() & last.keys():
            links+=1
            changes+=int(last[k]!=current[k])
        last=current
        feet=lambda z:np.column_stack(((z[:,0]+z[:,2])/2,z[:,3]))
        distances.extend(np.linalg.norm(feet(x)-feet(y),axis=1))
    return dict(matched=matched,missing=sum(map(len,ref.values()))-matched,
                extra=sum(map(len,trial.values()))-matched,changes=changes,links=links,
                gt1px=int((np.array(distances)>1).sum()),max_px=round(float(max(distances)),2))

rows=[]
for folder in sorted(root.glob("*-full")):
    if not (folder/"tiles.json").exists():continue
    ref=read(folder)
    for p in sorted(root.glob(folder.name[:-4]+"*")):
        if not (p/"tiles.json").exists():continue
        log=json.loads((p/"tiles.json").read_text())
        r=json.loads((p/"summary.json").read_text())["results"]
        result=dict(run=p.name,seconds=r["elapsed_seconds"],ids=r["unique_tracks"],
                    calls=sum(t["calls"] for t in log),skip=sum(t["skips"] for t in log),
                    **compare(ref,read(p)))
        rows.append(result)
        print(result)
if len(rows)==9:
    (root/"comparison.json").write_text(json.dumps(rows,indent=2))
