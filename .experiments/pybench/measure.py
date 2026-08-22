"""Measure detection time and per-frame metrics from the project root."""
import time
start = time.perf_counter()
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
os.environ["YOLO_AUTOINSTALL"] = "false"
import psutil
import torch
from video_intelligence import l1

original = l1.RoadUserDetector.detect
frames = []

def measured(*args, **kwargs):
    t = time.perf_counter()
    result = original(*args, **kwargs)
    seconds = time.perf_counter() - t
    digest = hashlib.sha256()
    for arr in (result.boxes, result.scores, result.classes):
        digest.update(arr.tobytes())
    frames.append((len(result), digest.hexdigest(), seconds))
    return result

l1.RoadUserDetector.detect = measured
parser = l1.build_parser()
args = parser.parse_args()
l1.validate_args(parser, args)
report = l1.run(args)
torch.cuda.synchronize()
stats = dict(wall=time.perf_counter()-start, cpu=time.process_time(),
             peak_ram_mib=psutil.Process().memory_info().peak_wset/2**20,
             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
             peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
             python=sys.version.split()[0], torch=torch.__version__,
             device=torch.cuda.get_device_name(), detections=sum(f[0] for f in frames),
             detect_seconds=sum(f[2] for f in frames), fps=report["results"]["analysis_fps"])
out = Path(args.output_dir)
for name in ("tracks.csv", "track_summaries.csv"):
    stats[name] = hashlib.sha256((out/name).read_bytes()).hexdigest()
print(stats)
(out/"metrics.json").write_text(json.dumps(dict(stats, frames=frames), indent=2))
