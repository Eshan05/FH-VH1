"""Sample cross-sectional occupancy outside the two evaluation intervals, not new IDs."""
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
import cv2
import torch

here = Path(__file__).resolve()
repo = here.parents[3]
base = here.parents[1] / 'approach-flow'
sys.path.insert(0, str(repo))
from video_intelligence.l1 import RoadUserDetector


def sweep():
    weight = repo / '.experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt'
    if not weight.is_file():
        raise FileNotFoundError(weight)
    target = base / 'occupancy.csv'
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    device = '0' if torch.cuda.is_available() else 'cpu'
    print('Sampling on', device, flush=True)
    det = RoadUserDetector('geotrax', str(weight), device, 1280, .30, .45, 250, False)
    rows = []
    for i, file in enumerate(sorted((base / 'observations').glob('*.jpg'), key=lambda a:int(a.stem))):
        im = cv2.imread(str(file))
        if im is None:
            raise IOError(file)
        d = det.detect(im, 'tiled', 1280, .2, 'ownership', [])
        for box, score, kind in zip(d.boxes, d.scores, d.classes):
            l,t,r,b = map(float,box)
            rows.append((int(file.stem),det.names[kind],score,(l+r)/2,(t+b)/2,r-l,b-t))
        if i % 25 == 0:
            print(i+1, file.stem, len(rows), flush=True)
    if not rows:
        raise ValueError('No observations')
    with target.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow('source_frame kind confidence x y length width'.split())
        w.writerows(rows)
    print('Vehicle detections (not distinct vehicles):',len(rows))


if __name__ == '__main__':
    sweep()
