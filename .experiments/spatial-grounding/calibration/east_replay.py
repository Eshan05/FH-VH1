"""Replay the existing detector and tracker once, from the old start through EOF."""
import argparse
import json

from junction_transfer import collect, replay, repo, stride, cv2, pd
from approach_views import base, FPS
from road_strips import capfile

dest = base.parent / 'eastbound'
run = dest / 'continuous'


def schedule():
    prior = sorted(pd.read_csv(base/'positions.csv', usecols=['source_frame']).source_frame.unique())
    cap = cv2.VideoCapture(str(capfile))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .001:
            raise ValueError('Missing or different source')
        stop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    first = int(prior[0])
    frames = list(range(first, stop, stride))
    if frames[:len(prior)] != prior or len(frames) <= len(prior):
        raise ValueError('Not an extension of the existing sample times')
    return {round(first/FPS): frames}


def check_settings():
    def config(folder):
        return json.loads((repo/'artifacts'/folder/'summary.json').read_text())['config']

    old = config('l3/approach30/tracking')
    current = config('pybench/trtIntersection120')
    keys = ('backend model tracker device stride mode tile_size tile_merge overlap '
            'image_size roi_config confidence nms_iou track_high_confidence track_buffer fp16')
    difference = [k for k in keys.split() if old[k] != current[k]]
    if difference:
        raise ValueError(f'Settings changed: {difference}')


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('step', choices=('collect', 'project'))
    step = args.parse_args().step
    cv2.setNumThreads(2)
    check_settings()
    clips = schedule()
    key, = clips
    print(key, 's through last sample', clips[key][-1], len(clips[key]), 'frames', flush=True)
    if step == 'collect':
        dest.mkdir(exist_ok=True)
        collect(run, clips)
    else:
        if (run/f'input-{key}.csv').exists():
            raise FileExistsError('Projected tracks already saved')
        replay(run, clips)
