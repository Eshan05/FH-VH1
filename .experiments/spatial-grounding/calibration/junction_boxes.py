"""Isolate cross-class duplicates using the very same detector output and FastTracker."""
from collections import defaultdict,Counter
import json
from junction_transfer import (repo,advance,schedule,challenge,turns,extra,stress,returns,
                               np,pd,dest,stride)

trial = dest/'box-check'
FOUR_WHEELS = {2,4,5,6}


def windows():
    for folder,clips in [(extra,schedule()),(stress,challenge),(returns,turns)]:
        for clip,seq in clips.items():
            yield folder,clip,seq


def collapse(a):
    runs = defaultdict(list)
    for i,row in enumerate(a):
        runs[tuple(row[:4])].append(i)
    keep = np.ones(len(a),bool)
    audit = []
    for idx in runs.values():
        if len(idx)<2:
            continue
        c = {int(a[i,5]) for i in idx}
        if len(c)<2 or not c<=FOUR_WHEELS:
            continue
        win = max(idx,key=lambda i:a[i,4])
        keep[idx] = False
        keep[win] = True
        audit.append([*a[win,:4],int(a[win,5]),a[win,4],len(idx)-1,max(a[i,4] for i in idx if i!=win)])
    return a[keep],audit


def run():
    import torch
    from video_intelligence import l1
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if cfg['tracker']!='fasttrack' or cfg['stride']!=stride:
        raise ValueError('Incompatible cache')
    # This tracker does not use image appearance. Verify it reproduces every
    # class, ID and centre before accepting the null-image control.
    image = np.zeros((2160,3840,3),np.uint8)
    trial.mkdir(exist_ok=True)
    groups,summary,changed = [],[],[]
    for folder,clip,seq in windows():
        expected = pd.read_csv(folder/'tracks.csv')
        expected = expected[expected['clip']==clip].reset_index(drop=True)
        cached = {f:np.load(folder/f'{f}.npy') for f in seq}
        for reduce in [False,True]:
            tracker = l1.make_tracker(cfg['tracker'],cfg['track_high_confidence'],cfg['confidence'],
                                      cfg['track_buffer'],cfg['device'])
            classes,ids,rows = defaultdict(Counter),{},[]
            for f,a in cached.items():
                if reduce:
                    a,duplicates = collapse(a)
                    groups.extend([clip,f,*v] for v in duplicates)
                for row in advance(l1,tracker,classes,ids,image,a):
                    rows.append([clip,f,*row])
            t = pd.DataFrame(rows,columns=expected.columns)
            if not reduce:
                pd.testing.assert_frame_equal(t,expected,rtol=0,atol=1.e-8)
            else:
                changed.append(t)
            counts = t[t.class_name.isin(['car','van','bus','truck'])]
            summary.append([clip,reduce,len(seq),sum(len(a) for a in cached.values()),
                            len(t),len(counts),counts.track_id.nunique()])
            print(*summary[-1],flush=True)
    pd.concat(changed).to_csv(trial/'tracks.csv',index=False)
    pd.DataFrame(groups,columns='clip frame x1 y1 x2 y2 class_id best removed next_score'.split()).to_csv(
        trial/'identical.csv',index=False)
    pd.DataFrame(summary,columns='clip dedup frames raw updates four_wheel_updates four_wheel_ids'.split()).to_csv(
        trial/'replay.csv',index=False)


if __name__=='__main__':
    run()
