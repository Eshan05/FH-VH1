"""Compare tile reuse policies from the project root with the TensorRT environment."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
from video_intelligence import l1

base = l1.RoadUserDetector

class Selective(base):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.cache = {}
        self.index = 0
        self.previous = {}

    def detect(self, frame, mode, size, overlap, merge, polygons):
        self.index += 1
        self.origin = frame.ctypes.data
        scores = {}
        if policy != "full":
            # Sample the green channel at the same locations every frame.
            for key in self.previous:
                y,x = key
                patch = frame[y:y+size:4,x:x+size:4,1]
                diff = np.abs(patch.astype(np.int16)-self.previous[key])
                scores[key] = float((diff>25).mean())
        self.skip = set()
        for key in sorted(scores,key=scores.get):
            # Never use a prediction older than one analyzed frame.
            if self.cache[key][0] != self.index-1:
                continue
            if policy=="quiet" and scores[key]<0.005:
                self.skip.add(key)
            if policy=="quarter" and len(self.skip)<len(scores)//4:
                self.skip.add(key)
        self.used = set()
        result = super().detect(frame,mode,size,overlap,merge,polygons)
        assert self.skip <= self.used
        log.append(dict(calls=len(self.used)-len(self.skip),skips=len(self.skip),
                        scores={str(k):v for k,v in scores.items()},reused=sorted(self.skip)))
        return result

    def _infer(self,tile):
        y,offset=divmod(tile.ctypes.data-self.origin,tile.strides[0])
        key=(y,offset//tile.strides[1])
        assert key not in self.used
        self.used.add(key)
        if policy!="full":
            self.previous[key]=tile[::4,::4,1].copy()
        if key in self.skip:
            return self.cache[key][1]
        out=super()._infer(tile)
        self.cache[key]=(self.index,out)
        return out

l1.RoadUserDetector=Selective
root=Path("artifacts/pybench/reuse")
cases=[("Intersection",120),("Multi_Road",120),("Intersection",330)]
for idx,(view,start) in enumerate(cases):
    order=["full","quiet","quarter"]
    for policy in order[idx:]+order[:idx]:
        out=root/f"{view}{start}-{policy}"
        if (out/"tiles.json").exists():
            continue
        log=[]
        args=l1.build_parser().parse_args([
            f"artifacts/originals/{view}_Merged.MP4","--backend","ednet-trt",
            "--model",".experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine",
            "--device","0","--start",str(start),"--duration","5","--stride","6",
            "--confidence","0.15","--track-high-confidence","0.35","--output-dir",str(out)])
        r=l1.run(args)["results"]
        assert len(log)==25
        (out/"tiles.json").write_text(json.dumps(log,indent=2))
        print("TEST",out,r["analysis_fps"],sum(x["skips"] for x in log),flush=True)
