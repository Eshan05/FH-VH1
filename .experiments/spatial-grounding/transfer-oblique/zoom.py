from geometry_local import *
sys.path.insert(0,str(Path.cwd()))
sys.path.append(str(Path(".experiments/ednet-tensorrt-cpp/python-packages").resolve()))
from video_intelligence import l1
cfg=json.loads(Path("artifacts/pybench/trtIntersection120/summary.json").read_text())["config"]
det=l1.RoadUserDetector(cfg["backend"],cfg["model"],"0",1280,.15,.5,800,False)
d=np.load(out/"M-road.npz")
views,mats=d["views"],d["mats"]
times=[int(t) for fn in ("reference","extra") for t in json.loads((out/(fn+".json")).read_text())["M"]]
with (out/"zoom.jsonl").open("x") as fp:
    for f,a,mat in zip(d["frames"],views,mats):
        if not any(abs(f-t*30)<=60 for t in times):continue
        poly=transform(np.linalg.inv(mat),np.float32([[0,0],[64,0],[64,320],[0,320]]))
        lane=np.linalg.norm(poly[0]-poly[1])/3
        size=int(np.clip(1280*lane/48,256,min(a.shape[:2])))
        x,y=np.clip(np.rint(poly.mean(0)-size/2).astype(int),0,np.array(a.shape[1::-1])-size)
        im=cv2.resize(a[y:y+size,x:x+size],(1280,1280),interpolation=cv2.INTER_CUBIC)
        b=det.detect(im,"full",1280,.2,"ownership",[])
        pts=(b.boxes[:,:2]+b.boxes[:,2:])*size/2560+[x,y]
        print(json.dumps([int(f),size,pts.tolist()]),file=fp,flush=True)
