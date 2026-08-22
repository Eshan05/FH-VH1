"""Fresh, disjoint video slices. No training or endpoint scoring in collection."""
from collections import Counter, defaultdict
import json
import sys

from approach_pulse import repo, link, join
from approach_transfer import project, road
from approach_views import register, REPLAY, PULSE, FIND
from approach_assign import paint_link
from junction_views import (cv2, images, plane, ticks, base, np, pd, FPS, save, dest)

extra = dest/'time-check'
stress = dest/'outbound-check'
returns = dest/'return-check'
windows = [(110,120), (245,260)]
stride = 6
challenge = {220:list(range(round(220*FPS),round(240*FPS),stride))}
turns = {s:list(range(round(s*FPS),round(t*FPS),stride)) for s,t in [(0,29),(68,90)]}


def schedule():
    used = set(FIND) | set(pd.read_csv(PULSE).source_frame) | set(pd.read_csv(REPLAY).source_frame)
    used.update(pd.read_csv(base/'transfer'/'alignment.csv').source_frame)
    by_clip = {}
    for start,stop in windows:
        seq = list(range(round(start*FPS),round(stop*FPS),stride))
        if set(seq)&used:
            raise ValueError('Intervals overlap')
        by_clip[start] = seq
        used.update(seq)
    return by_clip


def advance(l1,tracker,classes,ids,img,a):
    d = l1.DetectionSet(a[:,:4].astype('float32'),a[:,4].astype('float32'),a[:,5].astype('int32'))
    names = l1.EDNET_CANONICAL_NAMES
    tracks = l1.compact_track_ids(l1.smooth_track_classes(
        l1.update_tracker(tracker,d,img,names),classes),ids)
    return [(r.track_id,names[r.class_id],(r.x1+r.x2)/2,(r.y1+r.y2)/2) for r in tracks]


def collect(folder,clips):
    import torch
    from video_intelligence import l1
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if cfg['backend']!='ednet-trt' or cfg['stride']!=stride:
        raise ValueError('Change in detector')
    polygons = l1.load_roi_polygons(str(repo/cfg['roi_config']),'Intersection_Merged.MP4',3840,2160)
    if not polygons or not (repo/cfg['model']).is_file():
        raise ValueError('No offline assets')
    folder.mkdir(exist_ok=True)
    target = folder/'alignment.csv'
    if target.exists():
        raise FileExistsError(target)
    det = None
    rows,frames = [],[]
    for start,seq in clips.items():
        tracker = l1.make_tracker(cfg['tracker'],cfg['track_high_confidence'],cfg['confidence'],
                                  cfg['track_buffer'],cfg['device'])
        classes, ids = defaultdict(Counter),{}
        for f,img,mat,count,error in register(seq):
            frames.append([f,count,error,*mat.ravel()])
            cache = folder/f'{f}.npy'
            if not cache.exists():
                if det is None:
                    det = l1.RoadUserDetector(cfg['backend'],str(repo/cfg['model']),cfg['device'],
                                              cfg['image_size'],cfg['confidence'],cfg['nms_iou'],800,cfg['fp16'])
                d = det.detect(img,cfg['mode'],cfg['tile_size'],cfg['overlap'],cfg['tile_merge'],polygons)
                with cache.open('xb') as fh:
                    np.save(fh,np.column_stack([d.boxes,d.scores,d.classes]))
            a = np.load(cache)
            for row in advance(l1,tracker,classes,ids,img,a):
                rows.append([start,f,*row])
            if len(frames)%10==0:
                print('New samples',len(frames),f,flush=True)
    names = ['source_frame','inliers','residual_px',*[f'h{i}' for i in range(9)]]
    pd.DataFrame(rows,columns='clip source_frame track_id class_name x y'.split()).to_csv(
        folder/'tracks.csv',index=False)
    pd.DataFrame(frames,columns=names).to_csv(target,index=False)


def alignment(folder=extra):
    data = pd.read_csv(folder/'alignment.csv')
    return {int(z[0]):z[3:].reshape(3,3) for z in data.to_numpy()}


def panels(folder,clips):
    mat = alignment(folder)
    picks = [f for seq in clips.values() for f in seq[5::10]]
    bounds = (1370,-100,2250,380)
    for f,raw in images(picks):
        save(folder/f'raw-{f}.png',ticks(plane(raw,mat[f],bounds),bounds))
    print('Picks:',picks)


def replay(folder,clips):
    mat = alignment(folder)
    tables = pd.read_csv(folder/'tracks.csv')
    confirmed = paint_link(pd.read_csv(REPLAY))
    for clip,seq in clips.items():
        raw = {}
        for f in seq:
            a = np.load(folder/f'{f}.npy')
            q = a[a[:,5]==3]
            raw[f] = np.column_stack([(q[:,:2]+q[:,2:4])/2,q[:,4]])
        # Same rider input as approach_transfer. Never join across the test clips.
        g = tables[tables['clip'].eq(clip)].drop(columns='clip')
        if g.track_id.max()>=10000 or set(g.source_frame)!=set(seq):
            raise ValueError('Unexpected track table')
        h = link(raw)
        h[['x','y']] /= 2
        h,_ = join(h)
        h[['x','y']] *= 2
        h['track_id'],h['class_name'] = 10000+h.id,'motorcycle'
        riders = h.rename(columns={'frame':'source_frame'})[g.columns]
        src = pd.concat([g[g.class_name!='motorcycle'],riders],ignore_index=True)
        t = project(src,mat)
        if folder!=extra:
            t = t.sort_values(['track_id','source_frame']).reset_index(drop=True)
            t['piece'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
            t = t.drop(columns='link')
        else:
            t = road(t,confirmed)
        t['clip'] = clip
        if t.duplicated(['track_id','source_frame']).any():
            raise ValueError('Double observation')
        t.to_csv(folder/f'input-{clip}.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    source,clips = ((stress,challenge) if '--stress' in sys.argv else
                    (returns,turns) if '--returns' in sys.argv else (extra,schedule()))
    if '--collect' in sys.argv:
        if '--replay' in sys.argv:
            raise SystemExit('Run --replay in a fresh process, without detector image hooks')
        collect(source,clips)
    if '--panels' in sys.argv:
        panels(source,clips)
    if '--replay' in sys.argv:
        replay(source,clips)
