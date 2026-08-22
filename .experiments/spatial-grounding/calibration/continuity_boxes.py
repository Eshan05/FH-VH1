"""Replay the previous exact-box trial on the longer clip. No detector run."""
from collections import Counter, defaultdict
import json

from continuity_source import clips, out, cv2, np, pd
from east_replay import repo, check_settings, stride
from junction_boxes import collapse
from junction_transfer import advance
from approach_transfer import project

trial = out/'boxes'


def assign_pieces(raw):
    t = raw.sort_values(['track_id','source_frame']).reset_index(drop=True)
    if t.duplicated(['source_frame','track_id']).any():
        raise ValueError('Non-exclusive observation')
    t['piece'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
    return t


def play(clip):
    import torch
    from video_intelligence import l1
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    check_settings()
    config = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if config['tracker']!='fasttrack' or config['stride']!=stride:
        raise ValueError('Different tracker')
    expected = pd.read_csv(clip.folder/'tracks.csv')
    original = pd.read_csv(clip.folder/f'input-{clip.name}.csv')
    target = trial/f'input-{clip.name}.csv'
    if target.exists():
        raise FileExistsError(target)
    trial.mkdir(parents=True,exist_ok=True)
    blank = np.zeros((2160,3840,3),np.uint8)
    identical = []
    for reduce in [False,True]:
        tracker = l1.make_tracker(config['tracker'],config['track_high_confidence'],config['confidence'],
                                  config['track_buffer'],config['device'])
        classes,ids,rows = defaultdict(Counter),{},[]
        for f in clip.frames:
            a = clip.boxes(f)
            if reduce:
                a,report = collapse(a)
                identical.extend([[f,*s] for s in report])
            for row in advance(l1,tracker,classes,ids,blank,a):
                rows.append([clip.name,f,*row])
        raw = pd.DataFrame(rows,columns=expected.columns)
        print('Dedup',reduce,'raw',len(raw),'IDs',raw.track_id.nunique(),flush=True)
        if not reduce:
            pd.testing.assert_frame_equal(raw,expected,rtol=0,atol=1.e-8)
            print('All original updates reproduced',flush=True)
    raw.to_csv(trial/'tracks.csv',index=False)
    pd.DataFrame(identical,columns='frame x1 y1 x2 y2 best_class best removed next'.split()).to_csv(
        trial/'duplicates.csv',index=False)
    if raw.track_id.max()>=10000:
        raise ValueError('Rider IDs not isolated')
    motor = project(raw[raw.class_name.ne('motorcycle')],clip.mats).drop(columns='link')
    riders = original[original.track_id.ge(10000)]
    assert riders.class_name.eq('motorcycle').all()
    table = assign_pieces(pd.concat([motor,riders[motor.columns]]))
    if set(table.source_frame)!=set(clip.frames):
        raise ValueError('Missing frame')
    table.to_csv(target,index=False)
    print('Repeated boxes',len(identical),'removed',sum(a[-2] for a in identical))


if __name__=='__main__':
    play(next(clips('main')))
