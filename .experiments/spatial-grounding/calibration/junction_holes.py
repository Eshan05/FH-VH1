"""Two-ended image and detector checks for gaps, never a rewrite of the track table."""
from collections import defaultdict
import json
import sys
from junction_transfer import repo,stride,alignment,stress,returns
from junction_paths import original
from junction_motion import flow_points,continue_flow,displacement
from junction_views import np,pd,cv2,S,T,transform,dest,out,box,plane,images,stabilization

here = dest/'gap-check'
other = here/'separate'
LIMIT = 8


def family(c):
    return 'four' if c in ('car','van','bus','truck') else c


def dataset(folder):
    if folder==here:
        return original()[0],stabilization()
    from junction_boxes import windows
    roster,mats = [],{}
    for root,clip,_ in windows():
        g = pd.read_csv(root/f'input-{clip}.csv')
        roster.append(g[~g.class_name.isin(['person','bicycle'])].copy())
        mats.update(alignment(root))
    return pd.concat(roster,ignore_index=True),mats


def hidden(g):
    for count in [1,2]:
        start = (len(g)-count)//2
        yield 'hidden',g.iloc[start-1],g.iloc[start+count]


def holes(k,folder):
    if folder==other:
        from junction_routes import new_lines
        for source in (None,stress,returns):
            for z in new_lines(source):
                yield from hidden(z.path.assign(path_id=z.piece))
        return
    events = pd.read_csv(out/'movements.csv')
    for r in events[events.model.eq('road')].itertuples():
        g = k[k.path_id.eq(r.path_id)&k.source_frame.between(r.entry_frame,r.exit_frame)]
        if r.counted:
            yield from hidden(g)
        elif r.status=='gap':
            for j in np.flatnonzero(g.source_frame.diff().gt(stride)):
                yield 'gap',g.iloc[j-1],g.iloc[j]


def tasks(k,folder,*,pairs=None):
    items = []
    for index,(kind,a,b) in enumerate(holes(k,folder) if pairs is None else pairs):
        after = k[(k.source_frame==b.source_frame)&k.track_id.ne(b.track_id)&
                  k.class_name.map(family).eq(family(a.class_name))]
        picks = [('actual',b)]
        if len(after):
            d = np.hypot(after.x-b.x,after.y-b.y)
            picks.append(('swapped',after.loc[d.idxmin()]))
        for test,q in picks:
            n = (int(q.source_frame-a.source_frame)//stride)-1
            if n not in (1,2):
                raise ValueError('Not a short gap')
            items.append(dict(case=index,sample=kind,trial=test,track_id=a.track_id,path_id=a.path_id,
                              first=int(a.source_frame),last=int(q.source_frame),missing=n,
                              x0=a.x,y0=a.y,x1=q.x,y1=q.y,vehicle=family(a.class_name),
                              next_id=q.track_id))
    return pd.DataFrame(items)


def follow(frames,x,y,small):
    w = 9 if small else 14
    start = flow_points(frames[0],x-box[0],y-box[1],w,w)
    at = start.copy()
    keep = np.ones(len(start),bool)
    for n,(a,b) in enumerate(zip(frames,frames[1:]),1):
        if keep.any():
            at[keep],valid = continue_flow(a,b,at[keep])
            keep[keep] = valid
        if not n%stride:
            dx,dy,hits = displacement(start,at,keep)
            yield x+dx,y+dy,hits


def inspect(folder,*,inputs=None,pairs=None):
    from approach_views import register
    k,mats = dataset(folder) if inputs is None else inputs
    todo = tasks(k,folder,pairs=pairs)
    folder.mkdir(exist_ok=True)
    todo.to_csv(folder/'cases.csv',index=False)
    begin,finish = todo['first'].min(),todo['last'].max()
    active = sorted({f for t in todo.itertuples() for f in range(t.first,t.last+1)})
    cache,predictions,registrations = {},[],[]
    fresh = folder==other or inputs is not None
    source = (register(active) if fresh else
              ((f,img,mats[f],None,None) for f,img in images(active)))
    for f,raw,mat,count,err in source:
        if fresh:
            registrations.append([f,count,err])
            if len(registrations)%250==0:
                print('Registered',len(registrations),'of',len(active),flush=True)
        im = plane(raw,mats.get(f,mat))
        cache[f] = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        for r in todo[todo['last'].eq(f)].itertuples():
            buf = [cache[t] for t in range(r.first,r.last+1)]
            p = list(follow(buf[:-1],r.x0,r.y0,r.vehicle=='motorcycle'))
            q = list(follow(buf[:0:-1],r.x1,r.y1,r.vehicle=='motorcycle'))
            for i,(u,v) in enumerate(zip(p,reversed(q),strict=True),1):
                predictions.append([r.case,r.trial,r.first+i*stride,*u,*v])
        cache = {t:img for t,img in cache.items() if f-t<3*stride}
    columns = 'case trial source_frame ax ay a_count bx by b_count'.split()
    pd.DataFrame(predictions,columns=columns).to_csv(folder/'carry.csv',index=False)
    if registrations:
        pd.DataFrame(registrations,columns=['source_frame','inliers','error']).to_csv(
            folder/'frames.csv',index=False)
    print(len(todo),len(predictions),'between',begin,finish)


def detect(folder,*,matrices=None):
    # Input tile centre depends on the before observation only, never the answer.
    # Both branches use exactly the same crops, not crops following the ID.
    import torch
    from video_intelligence import l1
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if cfg['backend']!='ednet-trt' or cfg['image_size']!=1280 or cfg['track_high_confidence']!=.35:
        raise ValueError('Detector changed')
    target = folder/'proposals.csv'
    if target.exists():
        raise FileExistsError(target)
    detector = l1.RoadUserDetector(cfg['backend'],str(repo/cfg['model']),cfg['device'],
                                  cfg['image_size'],cfg['confidence'],cfg['nms_iou'],800,cfg['fp16'])
    todo = pd.read_csv(folder/'cases.csv')
    frames = defaultdict(list)
    for q in todo[todo.trial.eq('actual')].itertuples():
        for f in range(q.first+stride,q.last,stride):
            frames[f].append(q)
    mats = dataset(folder)[1] if matrices is None else matrices
    records,crops = [],[]
    for f,raw in images(frames):
        mat = S@T@mats[f]
        for q in frames[f]:
            cx,cy = transform(np.linalg.inv(mat),np.array([[q.x0,q.y0]]))[0]
            for size in (1280,640):
                x,y = np.rint(np.clip([cx-size/2,cy-size/2],0,[raw.shape[1]-size,raw.shape[0]-size])).astype(int)
                tile = raw[y:y+size,x:x+size]
                if size!=1280:
                    tile = cv2.resize(tile,(1280,1280),interpolation=cv2.INTER_LINEAR)
                pred = detector.detect(np.ascontiguousarray(tile),'full',1280,.2,'ownership',[])
                crops.append([q.case,f,size,x,y,len(pred.boxes)])
                if not len(pred.boxes):
                    continue
                mid = (pred.boxes[:,:2]+pred.boxes[:,2:])/2
                points = transform(mat,(mid+.5)*(size/1280)-.5+[x,y])
                for i,(p,c,score) in enumerate(zip(points,pred.classes,pred.scores,strict=True)):
                    records.append([q.case,f,size,i,*p,l1.EDNET_CANONICAL_NAMES[c],score])
        if len(crops)%40==0:
            print('Crops',len(crops),flush=True)
    pd.DataFrame(crops,columns='case source_frame size left top detections'.split()).to_csv(
        folder/'crops.csv',index=False)
    pd.DataFrame(records,columns='case source_frame size index x y name score'.split()).to_csv(target,index=False)


def score(folder,*,tracks=None):
    k = dataset(folder)[0] if tracks is None else tracks
    carry = pd.read_csv(folder/'carry.csv')
    cases = pd.read_csv(folder/'cases.csv')
    raw = pd.read_csv(folder/'proposals.csv')
    raw['vehicle'] = raw.name.map(family)
    rows = []
    for r in carry.merge(cases,on=['case','trial'],validate='many_to_one').itertuples():
        sep = np.hypot(r.ax-r.bx,r.ay-r.by)
        status = 'confirmed'
        if min(r.a_count,r.b_count)<4:
            status = 'flow missing'
        elif sep>LIMIT:
            status = 'motion disagreement'
        options = raw[raw.case.eq(r.case)&raw.source_frame.eq(r.source_frame)&raw.vehicle.eq(r.vehicle)]
        z = options[(np.hypot(options.x-r.ax,options.y-r.ay)<=LIMIT)&
                    (np.hypot(options.x-r.bx,options.y-r.by)<=LIMIT)]
        z = z.sort_values('score',ascending=False)
        x=y=confidence=near=error=np.nan
        if status=='confirmed':
            if z.empty:
                status = 'no strong detection'
            else:
                pick = z.iloc[0]
                x,y,confidence = pick.x,pick.y,pick.score
                at = k[k.source_frame.eq(r.source_frame)]
                other = at[at.track_id.ne(r.track_id)]
                near = np.hypot(other.x-x,other.y-y).min()
                if confidence<.35:
                    status = 'no strong detection'
                elif (np.hypot(z.x-x,z.y-y)>LIMIT).any():
                    status = 'conflicting proposals'
                elif near<=LIMIT:
                    status = 'competing track'
                if r.sample=='hidden':
                    truth = at[at.track_id.eq(r.track_id)].iloc[0]
                    error = np.hypot(truth.x-x,truth.y-y)
        tight = status=='confirmed' and near>2*LIMIT
        corroborated = (status=='no strong detection' and near>2*LIMIT and confidence>.15
                        and z['size'].nunique()==2 and np.hypot(z.x-x,z.y-y).max()<=LIMIT)
        rows.append([r.case,r.sample,r.trial,r.track_id,r.source_frame,r.missing,r.a_count,r.b_count,
                     sep,len(z),z['size'].nunique(),status,x,y,confidence,near,error,tight,corroborated])
    names = ('case sample trial track_id source_frame missing before after mismatch candidates scales '
             'status x y score competitor_px heldout_error_px isolated weak_two_scale').split()
    t = pd.DataFrame(rows,columns=names)
    t['ok'] = t.status.eq('confirmed')
    t['whole'] = t.groupby(['case','trial']).ok.transform('all')
    t['accepted'] = t.groupby(['case','trial']).isolated.transform('all')
    t['loose'] = (t.isolated|t.weak_two_scale).groupby([t.case,t.trial]).transform('all')
    t.to_csv(folder/'results.csv',index=False,float_format='%.6f')
    h = t.drop_duplicates(['case','trial'])
    print(h.groupby(['sample','trial','missing']).agg(n=('case','size'),first=('whole','sum'),
          final=('accepted','sum'),weak_included=('loose','sum')))
    print(t[t['sample'].eq('gap')&t.trial.eq('actual')].round(2).to_string(index=False))
    z = t[t['sample'].eq('hidden')&t.trial.eq('actual')&t.accepted]
    print('Measured centre error',z.heldout_error_px.agg(['count','median','max']).round(3).to_dict())


if __name__=='__main__':
    cv2.setNumThreads(2)
    folder = other if '--extra' in sys.argv else here
    if '--inspect' in sys.argv:
        inspect(folder)
    if '--detect' in sys.argv:
        detect(folder)
    if '--score' in sys.argv:
        score(folder)
