"""Two disjoint 5 second clips. No map fitting and no retuning on their frames."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,json

from approach_pulse import root,repo,link,join
from approach_views import (np,pd,cv2,base,S,T,W,H,FPS,register,sheet,transform,
                            lanes,FIND,REPLAY,PULSE,images)
from approach_modes import faces,sample
from approach_assign import assign, paint_link
from approach_hold import moving_bodies,candidates
from approach_context import fringe,supplemental
from approach_extension import apply_cap
from approach_audit import compare,TOL
from road_metrics import BOUNDARY_FRACTION

HERE = base/'transfer'
MARKS = Path(__file__).with_name('approach_transfer.csv')
TIMES = [187,317]
STRIDE = 6
INDICES = [4,12,20]


def schedule():
    used = set(FIND)|set(pd.read_csv(PULSE).source_frame)|set(pd.read_csv(REPLAY).source_frame)
    clips = {}
    for sec in TIMES:
        f = round(FPS*sec)
        frames = list(range(f,f+round(5*FPS),STRIDE))
        if set(frames)&used:
            raise ValueError('Overlapping clip')
        used.update(frames)
        clips[sec] = frames
    return clips


def collect():
    from video_intelligence import l1
    import torch
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    model = repo/cfg['model']
    if not model.is_file() or cfg['backend']!='ednet-trt' or cfg['stride']!=STRIDE:
        raise FileNotFoundError('Expected local EDNet engine and original configuration')
    HERE.mkdir(exist_ok=True)
    clips = schedule()
    frames = [f for seq in clips.values() for f in seq]
    target = HERE/'alignment.csv'
    if target.exists():
        raise FileExistsError(target)
    stamps = [seq[i] for seq in clips.values() for i in INDICES]
    polygons = l1.load_roi_polygons(str(repo/cfg['roi_config']),Path(cfg['video']).name,3840,2160)
    if not polygons:
        raise ValueError('Missing Intersection ROI')
    det = None
    align,rows = [],[]
    for f,img,mat,count,error in register(frames):
        if any(f==v[0] for v in clips.values()):
            tracker = l1.make_tracker(cfg['tracker'],cfg['track_high_confidence'],
                                      cfg['confidence'],cfg['track_buffer'],cfg['device'])
            classes,ids = defaultdict(Counter),{}
            sec = next(s for s,q in clips.items() if f in q)
        align.append([f,count,error,*mat.ravel()])
        if f in stamps:
            sheet(cv2.warpPerspective(img,S@T@mat,(W,H)),f)
        cache = HERE/f'{f}.npy'
        if not cache.exists():
            if det is None:
                det = l1.RoadUserDetector(cfg['backend'],str(model),cfg['device'],cfg['image_size'],
                                          cfg['confidence'],cfg['nms_iou'],800,cfg['fp16'])
            d = det.detect(img,cfg['mode'],cfg['tile_size'],cfg['overlap'],cfg['tile_merge'],polygons)
            with cache.open('xb') as fh:
                np.save(fh,np.column_stack([d.boxes,d.scores,d.classes]))
        a = np.load(cache)
        d = l1.DetectionSet(a[:,:4].astype('float32'),a[:,4].astype('float32'),a[:,5].astype('int32'))
        names = l1.EDNET_CANONICAL_NAMES
        t = l1.compact_track_ids(l1.smooth_track_classes(
            l1.update_tracker(tracker,d,img,names),classes),ids)
        for r in t:
            rows.append([sec,f,r.track_id,names[r.class_id],(r.x1+r.x2)/2,(r.y1+r.y2)/2])
        if len(align)%5==0:
            print('Samples',len(align),'frame',f,'inliers',count,flush=True)
    if len(align)!=len(frames):
        raise ValueError('Incomplete clips')
    pd.DataFrame(rows,columns='clip source_frame track_id class_name x y'.split()).to_csv(
        HERE/'tracked.csv',index=False)
    pd.DataFrame(align,columns=['source_frame','inliers','residual_px',*[f'h{i}' for i in range(9)]]).to_csv(
        target,index=False)
    print('Review frames',stamps)


def project(t,mats):
    t = t.copy()
    for f,g in t.groupby('source_frame'):
        t.loc[g.index,['x','y']] = transform(S@T@mats[f],g[['x','y']])
    t['link'] = ''
    for name,part,p in faces():
        ok = sample(t,p).between(0,1)
        if t[ok].link.ne('').any():
            raise ValueError('Ambiguous link')
        t.loc[ok,'link'] = name
    return t


def road(t,confirmed):
    # Use the existing lane polygons and original border guard without
    # estimating new headings from these short tracks.
    t = t.sort_values(['track_id','source_frame']).reset_index(drop=True).copy()
    # As in the main L4 vehicle layer, people and bicycles are not lane users
    # in this table. Their source tracks are preserved for inspection.
    t.loc[t.class_name.isin(['person','bicycle']),'link'] = ''
    t['piece'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(STRIDE)).cumsum()
    t['direction'] = t.link.str[-1]
    t['motion'] = 'uncertain'
    for col in ('lane','candidate_lane'):
        t[col] = pd.Series(index=t.index,dtype='str')
    for label,a,b in lanes():
        ring = transform(S,np.vstack([a,b[::-1]])).astype('float32')
        width = np.median(np.linalg.norm(transform(S,a)-transform(S,b),axis=1))
        inside = t[t.link.eq(confirmed)]
        x = np.array([cv2.pointPolygonTest(ring,tuple(p),True) for p in inside[['x','y']].values])
        t.loc[inside.index[x>=0],'candidate_lane'] = label
        chosen = inside.index[x>BOUNDARY_FRACTION*width]
        if t.loc[chosen,'lane'].notna().any():
            raise ValueError('Overlapping primary claims')
        t.loc[chosen,'lane'] = label
    t = assign(t,confirmed)
    apply_cap(t)
    t['side'] = t.side.replace('',np.nan)
    t = fringe(t,STRIDE)
    t['side'] = t['where']
    return t


def alternative(seq,ids,mats):
    boxes = {f:np.load(HERE/f'{f}.npy') for f in seq}
    raw = {}
    for f,b in boxes.items():
        q = b[b[:,5]==3]
        raw[f] = np.column_stack([(q[:,:2]+q[:,2:4])/2,q[:,4]])
    rider = link(raw)
    rider[['x','y']] /= 2
    rider,_ = join(rider)
    rider[['x','y']] *= 2
    rider['track_id'] = 10000+rider.id
    rider['class_name'] = 'motorcycle'
    rider = rider.rename(columns={'frame':'source_frame'})[ids.columns]
    rebuilt = pd.concat([ids[ids.class_name!='motorcycle'],rider],ignore_index=True)
    active = project(rebuilt,mats)
    potential = moving_bodies({f:candidates(a) for f,a in boxes.items()},mats)
    t = supplemental(active,STRIDE,potential)
    return active,pd.concat([active,t[active.columns]],ignore_index=True) if len(t) else active.copy()


def run():
    previous = pd.read_csv(HERE/'tracked.csv')
    mats = {int(a[0]):a[3:].reshape(3,3) for a in pd.read_csv(HERE/'alignment.csv').to_numpy()}
    marks = pd.read_csv(MARKS)
    marks['y'] = marks.sheet_y-36
    marks['label_id'] = marks.index+1
    results,totals,limits = [],[],[]
    confirmed = paint_link(pd.read_csv(REPLAY))
    for sec,seq in schedule().items():
        ids = previous[previous['clip'].eq(sec)].drop(columns='clip')
        if ids.track_id.max()>=10000 or set(ids.source_frame)!=set(seq):
            raise ValueError('Missing FastTrack observations')
        g = marks[marks.source_frame.isin(seq)]
        if set(g.source_frame)!=set(seq[i] for i in INDICES):
            raise ValueError('Wrong review frames')
        riders,more = alternative(seq,ids,mats)
        for method,inp in [('baseline',project(ids,mats)),('riders',riders),('support',more)]:
            t = road(inp,confirmed)
            if method=='support':
                t['side'] = t.side.mask(t.fringe.ne(''),t.fringe)
            if t.duplicated(['track_id','source_frame']).any():
                raise ValueError('Non-unique centre')
            t.to_csv(HERE/f'{sec}-{method}.csv',index=False,float_format='%.7f')
            vehicles = t[~t.class_name.isin(['person','bicycle'])]
            r = compare(g,vehicles,method)
            for limit in (TOL/2,3*TOL/4,TOL):
                m = compare(g,vehicles,method,limit)
                n = m[m.mark.isin(['m','o'])].side_result.value_counts()
                limits.append([sec,method,limit,*[n.get(z,0) for z in
                               ['agree','withheld','missing','wrong link','opposite']]])
            r['clip'] = sec
            results.append(r)
            for label,pick in [('painted',r.expected_link.eq(confirmed)),('unmarked',r.expected_link.ne(confirmed))]:
                sub = r[pick]
                q = sub[sub.mark.isin(['m','o'])]
                cnt = q.side_result.value_counts()
                totals.append([sec,method,label,len(q),*[cnt.get(k,0) for k in
                    ['agree','withheld','missing','wrong link','opposite']],
                    (sub.side_result=='parked pick').sum(),(sub.side_result=='ambiguous pick').sum()])
    labels = 'clip method type clear agree withheld missing link_error opposite on_parked on_ambiguous'.split()
    df = pd.DataFrame(totals,columns=labels)
    print(df.to_string(index=False))
    pd.concat(results,ignore_index=True).to_csv(HERE/'checks.csv',index=False,float_format='%.5f')
    df.to_csv(HERE/'scores.csv',index=False)
    pd.DataFrame(limits,columns='clip method tolerance_px agree withheld missing link_error opposite'.split()
                 ).to_csv(HERE/'sensitivity.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--collect' in sys.argv:
        collect()
    else:
        run()
