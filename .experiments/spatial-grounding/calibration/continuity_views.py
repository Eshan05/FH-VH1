"""One frozen cohort, all remaining breaks. Test rotated crops in isolation."""
from collections import defaultdict
import json
import sys

from continuity_source import out, cv2, clips, pd, np, images, stride, primary
from continuity_traffic import trial as baseline
from continuity_gaps import optical
from approach_views import transform
from east_replay import repo

trial = out/'views'


def table(c):
    return pd.read_csv(baseline/f'input-{c.name}.csv',low_memory=False)


def controls(t,gap,small,travel,used):
    start = t[t.class_name.eq('motorcycle')==small]
    later = start.groupby('piece')[['source_frame','x','y']].shift(-gap-1)
    distance = np.hypot(later.x-start.x,later.y-start.y)
    clear = start.source.eq('tracker') & later.source_frame.notna()
    choices = pd.DataFrame(dict(index=start.index,delta=(distance-travel).abs(),tag=start.track_id))
    return choices[clear & ~choices.tag.isin(used)].sort_values(['delta','index'])


def tasks():
    entries = pd.read_csv(baseline/'entries.csv')
    data = {c.name:table(c) for c in clips()}
    at = {f:g for t in data.values() for f,g in t.groupby('source_frame')}
    rows,used = [],defaultdict(set)
    def add(sample,tag,a,b,n):
        size = a.class_name=='motorcycle'
        others = at[b.source_frame]
        pool = others[(others.track_id!=a.track_id)&others.class_name.eq('motorcycle').eq(size)]
        alt = pool.loc[np.hypot(pool.x-b.x,pool.y-b.y).idxmin()]
        for label,v in [('actual',b),('swapped',alt)]:
            rows.append(dict(case=n,clip=tag,track_id=a.track_id,first=a.source_frame,last=b.source_frame,
                x0=a.x,y0=a.y,x1=v.x,y1=v.y,next_id=v.track_id,vehicle='motorcycle' if size else 'larger',
                missing=(b.source_frame-a.source_frame)//stride-1,sample=sample,trial=label))
    # Select by observed displacement and family only. Use distinct bodies,
    # not forty windows on a single clean vehicle.
    main = data[primary]
    for r in entries.itertuples():
        g = main[main.track_id.eq(r.track_id)&main.source_frame.ge(r.upstream)]
        for j in np.flatnonzero(g.source_frame.diff().gt(stride)):
            a,b = g.iloc[j-1],g.iloc[j]
            add('gap',primary,a,b,len(rows)//2)
            n = (b.source_frame-a.source_frame)//stride-1
            total = np.hypot(b.x-a.x,b.y-a.y)
            best = []
            for tag,t in data.items():
                if tag==primary:
                    continue
                rank = controls(t,n,a.class_name=='motorcycle',total,used[tag])
                if len(rank):
                    best.append((rank.delta.iloc[0],tag,int(rank.index[0])))
            _,tag,i = min(best)
            u,v = data[tag].loc[i],data[tag].loc[i+n+1]
            if u.piece!=v.piece or u.track_id!=v.track_id:
                raise ValueError('Invalid continuous control')
            used[tag].add(u.track_id)
            add('hidden',tag,u,v,len(rows)//2)
    q = pd.DataFrame(rows)
    if q[q['sample'].eq('gap')&q.trial.eq('actual')].missing.sum()!=entries.missing.sum():
        raise ValueError('Incomplete missing-time audit')
    return q


def tails():
    t = pd.read_csv(baseline/'entries.csv')
    eof = next(clips('main')).frames[-1]
    for i,p in enumerate(t[t.outcome.str.startswith('ends')].itertuples(),1):
        yield dict(case=-i,clip=primary,track_id=p.track_id,first=p.last,last=eof+stride,
                   x0=p.last_x,y0=p.last_y,vehicle='motorcycle' if p.kind=='motorcycle' else 'larger',
                   sample='tail',trial='actual')


def inverse(a,k,width=1280):
    # np.rot90 rotates counter-clockwise around the pixel-centre grid.
    p = np.array(a,dtype=float,copy=True)
    for _ in range(k):
        p = np.column_stack([width-1-p[:,1],p[:,0]])
    return p


def observe(todo):
    from video_intelligence import l1
    import torch
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if cfg['backend']!='ednet-trt' or cfg['image_size']!=1280:
        raise ValueError('Expected the frozen detector')
    detector = l1.RoadUserDetector(cfg['backend'],str(repo/cfg['model']),cfg['device'],
                                  cfg['image_size'],cfg['confidence'],cfg['nms_iou'],800,cfg['fp16'])
    lookup = {f:c.matrix(f) for c in clips() for f in c.frames}
    needed = defaultdict(list)
    for z in todo[todo.trial.eq('actual')].itertuples():
        for f in range(z.first+stride,z.last,stride):
            needed[f].append(z)
    done = 0
    detections,counts = [],[]
    for f,img in images(needed):
        mat = lookup[f]
        for z in needed[f]:
            raw = transform(np.linalg.inv(mat),np.array([[z.x0,z.y0]]))[0]
            x,y = np.rint(np.clip(raw-320,0,[img.shape[1]-640,img.shape[0]-640])).astype(int)
            tile = cv2.resize(img[y:y+640,x:x+640],(1280,1280),interpolation=cv2.INTER_LINEAR)
            for k in range(4):
                pred = detector.detect(np.ascontiguousarray(np.rot90(tile,k)),'full',1280,.2,'ownership',[])
                counts.append([z.case,f,k,x,y,len(pred.boxes)])
                if not len(pred.boxes):
                    continue
                mid = (pred.boxes[:,:2]+pred.boxes[:,2:])/2
                xy = transform(mat,(inverse(mid,k)+.5)/2-.5+[x,y])
                for j,(pt,kind,conf) in enumerate(zip(xy,pred.classes,pred.scores,strict=True)):
                    detections.append([z.case,f,k,j,*mid[j],*pt,l1.EDNET_CANONICAL_NAMES[kind],conf])
            done += 1
            if done%25==0:
                print('Observed',done,'sample crops',flush=True)
    pd.DataFrame(counts,columns='case source_frame view left top n'.split()).to_csv(trial/'crops.csv',index=False)
    pd.DataFrame(detections,columns='case source_frame view box u v x y name score'.split()).to_csv(
        trial/'detections.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    if not (trial/'cases.csv').exists():
        tasks().to_csv(trial/'cases.csv',index=False)
        pd.DataFrame(tails()).to_csv(trial/'tails.csv',index=False)
    cases = pd.read_csv(trial/'cases.csv')
    print(cases.groupby(['sample','trial']).missing.agg(['size','sum']))
    if 'flow' in sys.argv and not (trial/'carry.csv').exists():
        optical(cases,trial)
    if 'crops' in sys.argv and not (trial/'detections.csv').exists():
        observe(pd.concat([cases,pd.read_csv(trial/'tails.csv')],ignore_index=True))
