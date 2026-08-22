from pathlib import Path
import json, sys, statistics

sys.path[:0] = [str(Path(".experiments/ednet-tensorrt-cpp").resolve()), str(Path.cwd())]
import benchmark as b
from benchmark import cv2, torch, np
from scipy.optimize import linear_sum_assignment
from video_intelligence.l1 import tile_starts, EDNET_CLASS_REMAP
b.configure_imports()
from ednet import EDNet

def compare(a, c):
    assert a.shape == c.shape == (1, 300, 6)
    assert np.isfinite(a).all() and np.isfinite(c).all()
    def keep(x):
        return x[0,(x[0,:,4] > .15) & np.isin(x[0,:,5],list(EDNET_CLASS_REMAP))]
    x,y = keep(a),keep(c)
    # Align by original class and box, not score rank, which can change on ties.
    cost = np.abs(x[:,None,:4]-y[None,:,:4]).max(axis=2)
    cost[x[:,None,5]!=y[None,:,5]]=1e6
    i,j=linear_sum_assignment(cost)
    valid=cost[i,j]<1e6
    diff=np.abs(x[i[valid]]-y[j[valid]])
    raw_cost=np.abs(a[0,:,None,:4]-c[0,None,:,:4]).max(axis=2)
    raw_cost[a[0,:,None,5]!=c[0,None,:,5]]=1e6
    u,v=linear_sum_assignment(raw_cost)
    aligned=np.abs(a[0,u]-c[0,v])
    return dict(reordered=int((u!=v).sum()),aligned_max=float(aligned.max()),
                pt_count=len(x),trt_count=len(y),matched=int(valid.sum()),
                box_px=float(diff[:,:4].max(initial=0)),score=float(diff[:,4].max(initial=0)),
                raw_max=float(np.abs(a-c).max()))

@torch.inference_mode()
def main():
    net=EDNet(str(b.MODEL_ROOT/"ednet-medium.pt")).model.eval().cuda()
    engine=b.TensorRTRunner(b.MODEL_ROOT/"ednet-medium-1280-fp32.engine")
    rows=[]
    for view,times in [("Intersection",[5,60,120,220,330,350]),("Multi_Road",[5,60,120,180,240,295])]:
        cap=cv2.VideoCapture(f"artifacts/originals/{view}_Merged.MP4")
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC,t*1000)
            ok,frame=cap.read()
            assert ok and frame.shape[:2]==(2160,3840)
            for y in tile_starts(2160,1280,.2):
                for x in tile_starts(3840,1280,.2):
                    inp=b.to_tensor(frame[y:y+1280,x:x+1280])
                    torch.cuda.synchronize()
                    def run_pt():
                        out=net(inp)
                        return out[0] if isinstance(out,(tuple,list)) else out
                    calls={"pt":run_pt,"trt":lambda:engine(inp)[0]}
                    if not rows:
                        for fn in calls.values():
                            b.timed_cuda(fn,3,1)
                    row=dict(view=view,t=t,x=x,y=y)
                    outputs={}
                    for key in (["trt","pt"] if len(rows)%2 else ["pt","trt"]):
                        def run():
                            outputs[key]=calls[key]()
                        row[key]=b.timed_cuda(run,0,1)[0]
                    row.update(compare(*(outputs[k].cpu().numpy() for k in ("pt","trt"))))
                    rows.append(row)
            print(view,t,len(rows),flush=True)
        cap.release()
    for key in ("pt","trt"):
        print(key,b.summarize([r[key] for r in rows]))
    print("wins",sum(r["trt"]<r["pt"] for r in rows))
    print({k:sum(r[k] for r in rows) for k in ("pt_count","trt_count","matched")})
    print({k:max(r[k] for r in rows) for k in ("box_px","score","raw_max")})
    print("aligned",max(r["aligned_max"] for r in rows),sum(r["reordered"]>0 for r in rows))
    output = Path("artifacts/pybench/multi_trt.aligned.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2))

if __name__=="__main__":
    main()
