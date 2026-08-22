"""Sample GPU use during a tiled detection run from the project root."""
import os, sys, time, json, threading, statistics, hashlib
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
os.environ["YOLO_AUTOINSTALL"] = "false"
import pynvml as nv
import torch
from video_intelligence import l1

nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
original = l1.RoadUserDetector.detect
def detect(self, *args):
    if not samples:
        sample()
        threading.Thread(target=poll, daemon=True).start()
    if batch == 1:
        return original(self, *args)
    # Reuse the actual ROI selection and merge logic, not a separate tiling algorithm.
    tiles = []
    self._infer = lambda image: tiles.append(image) or l1.DetectionSet.empty()
    try:
        original(self, *args)
    finally:
        del self._infer
    predict = self.model.predict
    queued = []
    def grouped(source, **kwargs):
        if not queued:
            group = tiles[:batch]
            del tiles[:batch]
            queued.extend(predict(source=group, **kwargs))
            assert len(queued) == len(group)
        return [queued.pop(0)]
    self.model.predict = grouped
    try:
        result = original(self, *args)
        assert not tiles and not queued
        return result
    finally:
        del self.model.predict

def sample():
    samples.append([time.monotonic(), nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
        nv.nvmlDeviceGetTemperature(gpu,0), nv.nvmlDeviceGetClockInfo(gpu,1),
        nv.nvmlDeviceGetCurrentClocksEventReasons(gpu)])
def poll():
    while not stop.wait(.5):
        sample()

l1.RoadUserDetector.detect = detect
batch = int(sys.argv.pop(1))
samples = []
stop = threading.Event()
args = l1.build_parser().parse_args()
try:
    report = l1.run(args)
finally:
    stop.set()
out = Path(args.output_dir)
stats = dict(batch=batch, fps=report["results"]["analysis_fps"],
    tracks=report["results"]["unique_tracks"], peak_mib=torch.cuda.max_memory_reserved()/2**20,
    gpu_median=statistics.median(x[1] for x in samples), temp_max=max(x[2] for x in samples),
    clock_median=statistics.median(x[3] for x in samples), n=len(samples),
    power=sum(bool(x[4]&4) for x in samples), thermal=sum(bool(x[4]&96) for x in samples),
    sha=hashlib.sha256((out/"tracks.csv").read_bytes()).hexdigest())
print(stats,flush=True)
(out/"gpu.json").write_text(json.dumps(dict(stats, samples=samples)))
