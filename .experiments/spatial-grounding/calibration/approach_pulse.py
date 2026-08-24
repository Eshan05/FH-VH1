"""Run the same motorcycle input path as rider_runs.py rider_inputs on the earlier 10 s clip."""
from pathlib import Path
import json
import os
import sys
os.environ.setdefault('OPENCV_FFMPEG_THREADS','2')
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('YOLO_AUTOINSTALL','false')

import numpy as np
import cv2
import pandas as pd

root = Path(__file__).resolve().parents[1]
repo = root.parents[1]
dst = root/'approach-flow'
cache = dst/'pulse-inputs'
sys.path[:0] = [str(repo/'.experiments/ednet-tensorrt-cpp/python-packages'),str(repo),str(root)]
from motion_rule import link
from gap_join import join

video = 'Intersection_Merged.MP4'


def inputs(frames):
    from video_intelligence import l1
    polygons = l1.load_roi_polygons(str(repo/'configs/l1_rois.json'),video,3840,2160)
    cache.mkdir(exist_ok=True)

    class Cached(l1.RoadUserDetector):
        def __init__(self):
            self.nms_iou = .5
            self.max_detections = 800
            self._roi_mask_key = None

        def _infer(self, tile):
            x,y,b,s,c = next(self.raw)
            if tile.ctypes.data-self.frame.ctypes.data != y*self.frame.strides[0]+3*x:
                raise ValueError('Tile order changed')
            return l1.DetectionSet(np.array(b,np.float32).reshape(-1,4),np.array(s,np.float32),np.array(c,np.int32))

    def collect(detector, raw, f):
        d = detector.detect(raw,'tiled',1280,.2,'ownership',polygons)
        values = np.column_stack([d.boxes,d.scores,d.classes])
        np.save(cache/f'{f}.npy',values)

    net = Cached()
    net.frame = np.zeros((2160,3840,3),np.uint8)
    for file in sorted((root.parent/'tracking/merge/Intersection120').glob('*.json')):
        data = json.loads(file.read_text())
        if data['source'] not in frames or (cache/f"{data['source']}.npy").exists():
            continue
        net.raw = iter(data['raw'])
        collect(net,net.frame,data['source'])
        if next(net.raw,None) is not None:
            raise ValueError('Unconsumed detection tile')
    todo = [f for f in frames if not (cache/f'{f}.npy').exists()]
    if todo:
        raise FileNotFoundError(f'Cached Intersection120 detector tiles missing: {todo}')


def run():
    frames = sorted(pd.read_csv(repo/'artifacts/l3/pulse120/kinematics.csv').source_frame.unique())
    if not all((cache/f'{f}.npy').exists() for f in frames):
        inputs(frames)
    raw = {}
    for f in frames:
        d = np.load(cache/f'{f}.npy')
        b = d[d[:,5]==3]
        raw[f] = np.column_stack([(b[:,:2]+b[:,2:4])/2,b[:,4]])
    tracks = link(raw)
    tracks[['x','y']] /= 2
    r,pairs = join(tracks)
    r[['x','y']] *= 2
    r['fragment'] = tracks.id
    r.to_csv(dst/'pulse-riders.csv',index=False,float_format='%.6f')
    pairs.to_csv(dst/'pulse-joins.csv',index=False,float_format='%.5f')
    print('Frames, raw, retained, fragments, candidate joins:',
          len(raw),sum(map(len,raw.values())),len(r),tracks.id.nunique(),len(pairs))


if __name__=='__main__':
    cv2.setNumThreads(2)
    run()
