"""Continuity physical. See README.md for study names."""

import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from continuity_base import clips, stride, images, out, pd, np, cv2
from continuity_render import measurements
from east_routes import INBOUND, movie, clock, pixels, line, window, MINT, LIGHT, DARK
from approach_views import REPLAY, PPM, W, H, transform, save, S, links
from road_metrics import FPS, DWELL_S, SLOW_KMH, subsection, distance, along
from road_base import marked_tile, CX, PPM as TILE_PPM, BG, INK, GOLD, titles, text
from road_studies import frame_metrics, feature, box_sizes, image_edges, consensus, KEY, motion
from junction_geometry import match, flow_points, continue_flow

# --- continuity_bodies ---
# Measure visible ends of confirmed slow groups, without changing track decisions.


base = out/'result'/'map'
folder = out/'result'/'bodies'
marks = Path(__file__).with_name('continuity_ends.csv')


class Data:
    def __init__(self):
        self.clip = next(clips('main'))
        self.mats = self.clip.mats
        self.k = k = pd.read_csv(base/'positions.csv', low_memory=False)
        saved = k[['speed_basis','slow']].copy()
        geo, groups = measurements(k)
        pd.testing.assert_frame_equal(saved,k[saved.columns])
        expected = pd.read_csv(base/'groups.csv').rename(columns={'model_centre_span_m':'span_m'})
        expected['trailing_ids'] = expected.trailing_ids.fillna('').astype(str)
        pd.testing.assert_frame_equal(groups,expected,rtol=0,atol=1.e-8)
        lanes = frame_metrics(k,geo,groups)
        reference = pd.read_csv(base/'lanes.csv').rename(columns={
            'model_median_kmh':'median_kmh','model_max_centre_span_m':'max_span_m'})
        pd.testing.assert_frame_equal(lanes,reference,rtol=0,atol=1.e-8)
        self.geometry = geo
        self.lanes = {name:v.axis for name,v in geo.items()}
        self.groups = groups
        self.by_frame = dict(tuple(k.groupby('source_frame')))
        self.prefix = pd.read_csv(REPLAY,usecols=['source_frame']).source_frame.max()

    def peaks(self):
        late = self.groups[self.groups.source_frame.gt(self.prefix)]
        return late.loc[late.groupby(['lane','ids']).span_m.idxmax()].sort_values('source_frame')


def inspect(data):
    peaks = data.peaks()
    canvas = []
    tags = []
    for f,raw in images(peaks.source_frame):
        t = data.by_frame[f].set_index('track_id',drop=False)
        for z in peaks[peaks.source_frame.eq(f)].itertuples():
            ids = list(map(int,z.ids.split()))
            tags.append((f,z.lane,ids[0],ids[-1]))
            tiles = [marked_tile(data,t.loc[i],raw) for i in (ids[0],ids[-1])]
            left = np.full((len(tiles[0]),142,3),BG,np.uint8)
            titles(left,[text(8,34,str(f),20,INK),text(8,72,z.lane,18,INK),
                         text(8,109,f'{ids[0]} / {ids[-1]}',18,GOLD)])
            canvas.append(np.hstack([left,*tiles]))
    if (folder/'peaks.csv').exists():
        raise FileExistsError('Endpoint panels already exist')
    folder.mkdir(exist_ok=True,parents=True)
    for n in range(0,len(canvas),6):
        save(folder/f'ends-{1+n//6}.png',np.vstack(canvas[n:n+6]))
    pd.DataFrame(tags,columns=['source_frame','lane','tail','head']).to_csv(folder/'peaks.csv',index=False)
    print(len(tags),'peak pairs in the extension')


def replay(data, mask=None):
    """Recover the exact smoothed boxes; the raw detections do not share their centres."""
    import torch
    from continuity_base import repo, check_settings, collapse
    from video_intelligence import l1
    torch.set_num_threads(2)
    check_settings()
    config = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if config['tracker']!='fasttrack' or config['stride']!=stride:
        raise ValueError('Wrong replay settings')
    tracker = l1.make_tracker(config['tracker'],config['track_high_confidence'],config['confidence'],
                              config['track_buffer'],config['device'])
    classes, ids, rows = defaultdict(Counter), {}, []
    blank = np.zeros((2160,3840,3),np.uint8)
    names = l1.EDNET_CANONICAL_NAMES
    for f in data.clip.frames:
        a,_ = collapse(data.clip.boxes(f))
        d = l1.DetectionSet(a[:,:4].astype('float32'),a[:,4].astype('float32'),a[:,5].astype('int32'))
        updates = l1.smooth_track_classes(l1.update_tracker(tracker,d,blank,names),classes)
        for z in l1.compact_track_ids(updates,ids):
            rows.append((data.clip.name,f,z.track_id,names[z.class_id],(z.x1+z.x2)/2,
                          (z.y1+z.y2)/2,z.x1,z.y1,z.x2,z.y2))
    raw = pd.DataFrame(rows,columns='clip source_frame track_id class_name x y x1 y1 x2 y2'.split())
    expected = pd.read_csv(out/'boxes'/'tracks.csv')
    pd.testing.assert_frame_equal(raw[expected.columns],expected,rtol=0,atol=1.e-8)
    print('Reproduced',len(raw),'tracker updates')
    group = data.k[(data.k.queue if mask is None else mask) & data.k.source.eq('tracker')]
    box = raw.rename(columns={'track_id':'observed_id','x':'raw_x','y':'raw_y'})
    xy = ['x1','y1','x2','y2']
    found = group.merge(box[['source_frame','observed_id','raw_x','raw_y',*xy]],
                        on=['source_frame','observed_id'],validate='1:1')
    if len(found)!=len(group):
        raise ValueError('A tracked group member has no replay geometry')
    for f,g in found.groupby('source_frame'):
        centres = transform(data.clip.matrix(f),g[['raw_x','raw_y']])
        np.testing.assert_allclose(centres,g[['x','y']],rtol=0,atol=1.e-6)
    return found[KEY+['observed_id',*xy]]


def observe(data, boxes):
    k = data.k
    sizes = box_sizes(data,k[k.queue].merge(boxes,on=KEY+['observed_id'],validate='1:1'))
    tracks = k[k.queue].merge(sizes,on=KEY+['piece'],validate='1:1')
    by_frame = dict(tuple(tracks.groupby('source_frame')))
    steps, ends = [], []
    previous = prior = None
    for f,raw in images(data.clip.frames):
        if f in by_frame:
            for r in by_frame[f].itertuples():
                ends.append([f,r.track_id,*image_edges(data,raw,r)])
        strip = cv2.warpPerspective(raw,data.clip.matrix(f),(W,H))
        grey = cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
        current = data.by_frame[f]
        if previous is not None:
            same = previous[previous.piece.isin(current.piece)]
            centres = {r.track_id:(r.x,r.y) for r in same.itertuples()}
            for i,step in motion(prior,grey,centres).items():
                steps.append([f,i,*step])
        previous = current[current.queue_type & current.link.eq(INBOUND)]
        prior = grey
    edges = pd.DataFrame(ends,columns=KEY+['rear','front'])
    sizes = sizes.merge(edges,on=KEY,validate='1:1')
    sizes.to_csv(folder/'endpoints.csv',index=False)
    pd.DataFrame(steps,columns=KEY+['dx','dy','features','tested']).to_csv(folder/'flow.csv',index=False)
    print(len(steps),'optical increments and',len(sizes),'body observations')


def inspect_marks(sizes):
    peaks = pd.read_csv(folder/'peaks.csv')
    manual = pd.read_csv(marks)
    pd.testing.assert_frame_equal(peaks,manual[peaks.columns])
    rows = []
    for r in manual.itertuples():
        for side,i,x in [('rear',r.tail,CX-r.rear_x),('front',r.head,r.front_x-CX)]:
            row = sizes.loc[r.source_frame,i]
            a,b = TILE_PPM*row.chord/2, TILE_PPM*row[side]
            rows.append((r.source_frame,i,side,x,a,b,consensus(2*a,b)))
    audit = pd.DataFrame(rows,columns=KEY+['side','mark_px','box_px','edge_px','paired_px'])
    audit.to_csv(folder/'audit.csv',index=False,mode='x')
    q = audit.dropna(subset=['paired_px','mark_px'])
    print('Pairs checked:',len(q),'of',audit.mark_px.count(),'marked ends')
    for key in ['box_px','edge_px','paired_px']:
        print(key,'absolute error in inspection px p50 p90 max',
              np.round(np.percentile((q[key]-q.mark_px).abs(),[50,90,100]),2))


def speeds(data):
    # Use the last second of observed optical increments. Stop at missing flow
    # or a broken track even when the actor has the same numeric ID later.
    k = data.k.merge(pd.read_csv(folder/'flow.csv'),how='left',on=KEY,validate='1:1')
    n = int(np.ceil(FPS*DWELL_S/stride))
    series = k[['dx','dy']].groupby(k.piece).rolling(n,min_periods=n).sum().droplevel(0)
    k['flow_kmh'] = np.hypot(series.dx,series.dy)*FPS*3.6/(PPM*n*stride)
    k['flow_steps'] = k.dx.groupby(k.piece).rolling(n,min_periods=1).count().droplevel(0).astype(int)
    k['speed_delta'] = k.flow_kmh-k.speed_kmh
    cols = KEY+['piece','class_name','source','lane','envelope','station_m','inset_m',
              'speed_basis','speed_kmh','flow_steps','flow_kmh','speed_delta','queue_type','slow','queue']
    q = k[k.link.eq(INBOUND)][cols]
    q.to_csv(folder/'measurements.csv',index=False,mode='x')
    return q.set_index(KEY)


def span(axis,tail,head,rear,front):
    if not np.isfinite(rear+front):
        return 'unconfirmed end',np.nan,np.nan
    if tail-rear<0 or head+front>distance(axis)[-1]:
        return 'beyond survey',np.nan,np.nan
    return 'paired',tail-rear,head+front


def report(data):
    updates = speeds(data)
    sizes = pd.read_csv(folder/'endpoints.csv').set_index(KEY)
    rows, features = [], []
    for z in data.groups.itertuples():
        f = z.source_frame
        ids = list(map(int,z.ids.split()))
        speeds_now = updates.loc[[(f,i) for i in ids],'flow_kmh']
        motion_check = ('conflict' if speeds_now.gt(SLOW_KMH).any() else
                        'incomplete' if speeds_now.isna().any() else 'consistent')
        offsets = []
        for i,side in [(ids[0],'rear'),(ids[-1],'front')]:
            if (f,i) not in sizes.index:
                offsets.append(np.nan)
                continue
            s = sizes.loc[f,i]
            offsets.append(consensus(s.chord,s[side]))
        axis = data.lanes[z.lane]
        status,tail,head = span(axis,z.tail_m,z.head_m,*offsets)
        use = motion_check=='consistent' and status=='paired'
        record = dict(source_frame=f,time_s=f/FPS,lane=z.lane,ids=z.ids,vehicles=len(ids),
                   near_start=bool(z.near_start),near_end=bool(z.near_end),model_centre_span_m=z.span_m,
                   motion_check=motion_check,supported=int(speeds_now.count()),peak_flow_kmh=speeds_now.max(),
                   edge_check=status,qualified=use,tail_m=tail if use else np.nan,head_m=head if use else np.nan,
                   visible_m=head-tail if use else np.nan)
        rows.append(record)
        if use:
            features.append(feature('visible slow group','LineString',subsection(axis,tail,head),
                                    **{**record,'ids':ids}))
    table = pd.DataFrame(rows)
    table.to_csv(folder/'spans.csv',index=False,mode='x')
    doc = json.loads((base/'queues.geojson').read_text())
    doc.update(name='visible slow groups',features=features)
    with (folder/'visible.geojson').open('x') as stream:
        json.dump(doc,stream,separators=(',',':'),allow_nan=False)
    print(pd.crosstab(table.motion_check,table.edge_check,margins=True))
    print(table.nlargest(3,'model_centre_span_m').to_string(index=False))
    inspect_marks(sizes)


def run_continuity_bodies():
    cv2.setNumThreads(2)
    if sys.argv[1]=='inspect':
        inspect(Data())
    elif sys.argv[1]=='boxes':
        replay(Data()).to_csv(folder/'boxes.csv',index=False,mode='x')
    elif sys.argv[1]=='observe':
        if any((folder/name).exists() for name in ('endpoints.csv','flow.csv')):
            raise FileExistsError('Image checks exist')
        observe(Data(),pd.read_csv(folder/'boxes.csv'))
    elif sys.argv[1]=='report':
        report(Data())
    else:
        raise SystemExit('Choose inspect, boxes, observe or report')


# --- continuity_queues ---
# Observed slow groups on the left-hand approach, on the frozen clock.


QUEUES_W,QUEUES_H = 1600,900
ROAD = (46,44,39)
PAINT = (81,80,73)
MUTED = (170,164,138)
WEAK = (199,187,167)
PLUM = (168,157,243)


def bracket(view,xy,h):
    a,b = (int(xy[0]),int(xy[1]-h)),(int(xy[0]),int(xy[1]+h))
    cv2.line(view,a,b,DARK,7,16)
    cv2.line(view,a,b,MINT,4,16)


def dot(view,xy,r,shade):
    cv2.circle(view,tuple(xy),r+2,DARK,-1,16)
    cv2.circle(view,tuple(xy),r,shade,-1,16)


def largest(groups):
    return max(groups,key=lambda z:z.centre_m) if groups else None


class Display:
    def __init__(self):
        self.data = v = Data()
        self.status = pd.read_csv(folder/'checked.csv')
        self.by_frame = {f:list(g.itertuples()) for f,g in self.status.groupby('source_frame')}
        self.stats = pd.read_csv(base/'lanes.csv').set_index(['source_frame','lane'])
        self.road = window(0,16)
        self.map = window(0,8)
        self.world = self.map@S
        plate = np.full((262,QUEUES_W,3),(31,29,26),'uint8')
        for name,a,b in links():
            if name==INBOUND:
                cv2.fillPoly(plate,[pixels(self.map,np.vstack([a,b[::-1]]))],ROAD,16)
        labels = []
        for key,g in v.geometry.items():
            ring = pixels(self.world,g.ring)
            cv2.fillPoly(plate,[ring],(62,60,52),16)
            cv2.polylines(plate,[ring],True,(139,135,118),2,16)
            line(plate,pixels(self.world,g.axis),PAINT,2,False)
            stations = np.arange(0,distance(g.axis)[-1],10)
            for s,(x,y) in zip(stations,pixels(self.world,along(g.axis,stations)),strict=True):
                lab_y = 22 if key=='outer' else len(plate)-22
                near_edge = y-34 if key=='outer' else y+34
                cv2.line(plate,(x,near_edge),(x,(lab_y+17 if key=='outer' else lab_y-17)),PAINT,1,16)
                labels.append(text(x,lab_y,f'{int(s)} m',18,LIGHT,'mm'))
        titles(plate,labels)
        self.plate = plate

    def draw_group(self,z,t,near,plane):
        ids = list(map(int,z.ids.split()))
        first,last = t.loc[ids[0]],t.loc[ids[-1]]
        axis = self.data.lanes[z.lane]
        ends = [first.station_m,last.station_m]
        if z.supported:
            # Endpoint marks on the image are translated from the lane axis
            # to the actual lateral position of each outermost body.
            full = pixels(self.world,subsection(axis,z.tail_m,z.head_m))
            line(plane,full,MINT,7)
            for p in full[[0,-1]]:
                bracket(plane,p,16)
            inset = along(axis,[z.tail_m,z.head_m])-along(axis,ends)
            points = t.loc[[ids[0],ids[-1]],['east','north']].values+inset
            for p in pixels(self.road@S,points):
                bracket(near,p,15)
        line(plane,pixels(self.world,subsection(axis,*ends)),GOLD,5)
        for xy in pixels(self.road,t.loc[ids,['x','y']].values):
            dot(near,xy,5,GOLD)

    def row(self,f,lane,groups,y):
        vals = self.stats.loc[(f,lane)]
        members = [z for z in groups if z.lane==lane]
        q = largest(members)
        if vals.groups!=len(members):
            raise ValueError('Missing group in replay')
        median = f'{vals.model_median_kmh:.1f} km/h' if np.isfinite(vals.model_median_kmh) else '-'
        n = f'{q.vehicles} vehicles' if q else '-'
        centre = f'{q.centre_m:.1f} m' if q else '-'
        visible = f'{q.visible_m:.1f} m' if q and q.supported else '-'
        reason = {'speed conflict':'Speed conflict','beyond survey':'Outside limits',
                  'unconfirmed end':'End unclear'}
        verdict = reason.get(q.status,f'Motion: {q.motion_support} of {q.vehicles}') if q else 'No group'
        return [text(25,y,lane.title(),26,INK,bold=True),text(215,y,str(int(vals.centres)),26,INK),
                text(391,y,median,26,INK),text(634,y,n,26,INK),
                text(853,y,centre,27,GOLD if q else LIGHT,bold=True),
                text(1096,y,visible,27,MINT if q and q.supported else LIGHT,bold=True),
                text(1314,y,verdict,23,MINT if q and q.supported else PLUM if q else LIGHT)]

    def frame(self,f,img):
        board = np.full((QUEUES_H,QUEUES_W,3),BG,'uint8')
        near = board[64:294]
        near[:] = cv2.warpPerspective(img,self.road@self.data.clip.matrix(f),(QUEUES_W,len(near)),borderValue=BG)
        plane = board[356:618]
        plane[:] = self.plate
        t = self.data.by_frame[f]
        t = t[t.link.eq(INBOUND)].set_index('track_id')
        groups = self.by_frame.get(f,[])
        for z in groups:
            self.draw_group(z,t,near,plane)
        for r in t.itertuples():
            p = pixels(self.map,[[r.x,r.y]])[0]
            if not (0<=p[0]<QUEUES_W and 0<=p[1]<len(plane)):
                raise ValueError('Cropped point')
            dot(plane,p,7 if r.queue else 5 if r.queue_type else 3,GOLD if r.queue else WEAK)
        labels = [text(24,31,'Eastbound    /    Slow traffic on the left approach',28,INK,bold=True),
                  text(QUEUES_W-24,31,f'Baner Road      /      {clock(f)}      /      Frame {f}',23,LIGHT,'rm'),
                  text(24,323,'Painted lanes',25,INK,bold=True),
                  text(433,323,'Other centres',22,WEAK),text(743,323,'Slow-group centres',22,GOLD),
                  text(1124,323,'Visible ends with image support',22,MINT)]
        dot(board,(409,323),5,WEAK)
        dot(board,(718,323),7,GOLD)
        bracket(board,(1101,323),11)
        for x,title in [(25,'Lane'),(215,'Assigned'),(391,'Median speed'),(634,'Largest group'),
                        (853,'Centre span'),(1096,'Visible span'),(1314,'Image check')]:
            labels.append(text(x,658,title,21,LIGHT))
        for y in (685,810):
            cv2.line(board,(24,y),(QUEUES_W-24,y),PAINT,1,16)
        labels.extend(self.row(f,'outer',groups,715))
        labels.extend(self.row(f,'median',groups,774))
        labels.extend([text(25,837,'Group selected by centre span. Distances follow the measured lane, not a stop line.',21,LIGHT),
                       text(25,872,'The queue can continue beyond the paint. Unassigned vehicles stay visible on the map.',21,LIGHT)])
        titles(board,labels)
        return board


def run_continuity_queues():
    cv2.setNumThreads(2)
    panel = Display()
    stamps = panel.data.clip.frames
    peak = panel.status.loc[panel.status.visible_m.idxmax()]
    preview = '--preview' in sys.argv
    first = int(panel.status.loc[panel.status.status.eq('speed conflict'),'source_frame'].min())
    frames = [stamps[0],first,int(peak.source_frame),stamps[-1]] if preview else stamps
    stream = None if preview else movie(folder.parent/'queues.mp4',QUEUES_W,QUEUES_H,stride)
    try:
        for f,raw in images(frames):
            board = panel.frame(f,raw)
            if preview:
                save(folder/f'check-{f}.jpg',board)
            else:
                if f==int(peak.source_frame):
                    save(folder/'peak.jpg',board)
                stream.stdin.write(board.tobytes())
    finally:
        if stream:
            stream.stdin.close()
            if stream.wait():
                raise RuntimeError('Failed to encode')


# --- continuity_texture ---
# Secondary motion check on two separated textured windows, without new positions.


steps = int(np.ceil(DWELL_S*FPS/stride))


def controls(data):
    k = data.k
    mask = k.queue_type & k.lane.ne('')
    boxes = replay(data,mask)
    old = pd.read_csv(folder/'boxes.csv')
    same = old[KEY].merge(boxes,on=KEY,validate='1:1')
    pd.testing.assert_frame_equal(old,same,rtol=0,atol=1.e-8)
    raw = k[mask].merge(boxes,on=KEY+['observed_id'],validate='1:1')
    sizes = box_sizes(data,raw)
    return raw[KEY+['observed_id','piece','lane','class_name','queue','x','y']].merge(
                   sizes[KEY+['chord']],on=KEY,validate='1:1')


def anchors(now,centre,unit,half,adaptive):
    if not adaptive:
        return np.rint([centre+s*.85*half*unit for s in (-1,1)]).astype(int)
    # Rank texture on this frame, without looking at either match. Use only
    # the inner square for ranking to avoid favouring road/background edges.
    cross = np.array([-unit[1],unit[0]])
    inner = PPM//2
    limit = min(.85*half,half-inner)
    if limit<PPM+1:
        return None
    centers = []
    for side in (-1,1):
        best,point = 0,None
        for forward in np.linspace(max(.4*half,PPM+1),limit,3):
            for offset in (0,-inner,inner):
                x,y = np.rint(centre+side*unit*forward+cross*offset).astype(int)
                tile = now[y-inner:y+inner+1,x-inner:x+inner+1].astype('float32')
                if tile.shape!=(2*inner+1,2*inner+1):
                    continue
                grad = np.clip(np.array(np.gradient(tile)).reshape(2,-1),-40,40)
                score = np.linalg.eigvalsh(grad@grad.T)[0]
                if score>best:
                    best,point = score,(x,y)
        if point is None:
            return None
        centers.append(point)
    a,b = np.array(centers)
    return np.array(centers) if np.abs(a-b).max()>2*PPM else None


def collect(data, checks,adaptive=False):
    by_frame = dict(tuple(checks.groupby('source_frame')))
    history = deque(maxlen=steps)
    units = {}
    for lane,axis in data.lanes.items():
        a,b = transform(S,axis[[0,-1]])
        units[lane] = (b-a)/np.linalg.norm(b-a)
    rows = []
    for f,raw in images(data.clip.frames):
        now = cv2.cvtColor(cv2.warpPerspective(raw,data.clip.matrix(f),(W,H)),cv2.COLOR_BGR2GRAY)
        if len(history)==steps and f in by_frame:
            for r in by_frame[f].itertuples():
                if r.piece not in history[0][1]:
                    continue
                centre = np.array([r.x,r.y])
                points = anchors(now,centre,units[r.lane],r.chord*PPM/2,adaptive)
                # Test the widest baseline first, then the intermediate observations.
                for j,(prior,pos) in enumerate(history):
                    if points is None:
                        shift = np.full((2,2),np.nan)
                        points = shift
                    else:
                        shift = np.array([match(now,prior,x,y,PPM) for x,y in points])
                    error = np.hypot(*(shift[1]-shift[0]))
                    departure = np.linalg.norm(shift-(pos[r.piece]-centre),axis=1).max()
                    valid = bool(error<=2 and departure<=12)
                    rows.append((f,r.track_id,steps-j,*shift.ravel(),error,departure,valid,*points.ravel()))
                    if not valid:
                        break
        history.append((now,{r.piece:np.array([r.x,r.y]) for r in data.by_frame[f].itertuples()}))
    return pd.DataFrame(rows,columns=KEY+['back','rx','ry','fx','fy','error','departure','valid',
                                          'rear_x','rear_y','front_x','front_y'])


def assess(table,name='textures'):
    count = table[table.valid].groupby(KEY).size().rename('passes')
    t = table[table.back.eq(steps)].set_index(KEY).join(count)
    t['passes'] = t.passes.fillna(0).astype(int)
    dt = steps*stride/FPS
    t['rear_kmh'] = (np.hypot(t.rx,t.ry)*3.6/(PPM*dt)).where(t.passes.eq(steps))
    t['front_kmh'] = (np.hypot(t.fx,t.fy)*3.6/(PPM*dt)).where(t.passes.eq(steps))
    t['both_kmh'] = np.maximum(t.front_kmh,t.rear_kmh)
    q = pd.read_csv(folder/'measurements.csv').set_index(KEY)
    result = q.join(t[['passes','rear_kmh','front_kmh','both_kmh']],how='inner',validate='1:1')
    result.to_csv(folder/f'{name}.csv',mode='x')
    both = result.dropna(subset=['both_kmh','flow_kmh'])
    print('Eligible:',len(result),'both:',len(both))
    print(pd.crosstab(both.flow_kmh.le(SLOW_KMH),both.both_kmh.le(SLOW_KMH)))
    print('Threshold differences over 1 km/h:',len(both[both.flow_kmh.le(SLOW_KMH).ne(
          both.both_kmh.le(SLOW_KMH)) & (both.flow_kmh-SLOW_KMH).abs().gt(1)]))
    incomplete = result[result.queue & result.flow_kmh.isna()]
    print(incomplete[['passes','rear_kmh','front_kmh','speed_kmh']].round(2))
    return result


def run_continuity_texture():
    cv2.setNumThreads(2)
    if sys.argv[1]=='controls':
        controls(Data()).to_csv(folder/'controls.csv',index=False,mode='x')
    elif sys.argv[1] in ('collect','adaptive'):
        adaptive = sys.argv[1]=='adaptive'
        target = folder/('selected-offsets.csv' if adaptive else 'offsets.csv')
        if target.exists():
            raise FileExistsError(target)
        evidence = collect(Data(),pd.read_csv(folder/'controls.csv'),adaptive)
        evidence.to_csv(target,index=False,mode='x')
        assess(evidence,'selected' if adaptive else 'textures')
    else:
        raise SystemExit('Choose controls, collect or adaptive')


# --- continuity_support ---
# Check textured features across each half instead of relying on a roof centre.


def sample(now,r,u):
    length = r.chord*PPM/2
    radius = max(2,round(length/2))
    centre = np.array([r.x,r.y])
    samples = []
    for sign in (-1,1):
        p = flow_points(now,*(centre+u*sign*length/2),radius,PPM)
        delta = p[:,0,:]-centre
        along = delta@u*sign
        inside = (along>0)&(along<=length)&(np.abs(delta@np.array([-u[1],u[0]]))<=PPM)
        samples.append(p[inside])
    return samples


def robust(delta,mask):
    valid = delta[:,mask]
    if valid.shape[1]<4:
        return None,0
    residual = valid-np.median(valid,axis=1,keepdims=True)
    keep = (np.linalg.norm(residual,axis=2)<=1.5).all(axis=0)
    if keep.sum()<4 or keep.mean()<=.5:
        return None,0
    return np.median(valid[:,keep],axis=1),int(keep.sum())


def trace(now,history,starts):
    anchor = np.vstack(starts)
    valid = np.ones(len(anchor),bool)
    active = anchor.copy()
    displacements = []
    for past,_ in reversed(history):
        if valid.any():
            active[valid],good = continue_flow(now,past,active[valid])
            valid[valid] = good
        displacements.append(active[:,0]-anchor[:,0])
        now = past
    return np.stack(displacements),valid


def support_collect(data):
    checks = pd.read_csv(folder/'controls.csv')
    groups = dict(tuple(checks.groupby('source_frame')))
    history = deque(maxlen=steps)
    units = {}
    for lane,axis in data.lanes.items():
        a,b = transform(S,axis[[0,-1]])
        units[lane] = (b-a)/np.linalg.norm(b-a)
    records = []
    for f,raw in images(data.clip.frames):
        now = cv2.cvtColor(cv2.warpPerspective(raw,data.clip.matrix(f),(W,H)),cv2.COLOR_BGR2GRAY)
        batch,starts = [],[]
        if f in groups and len(history)==steps:
            for r in groups[f].itertuples():
                if r.piece in history[0][1]:
                    batch.append(r)
                    starts.extend(sample(now,r,units[r.lane]))
        if batch:
            delta,valid = trace(now,history,starts)
            first = 0
            for j,r in enumerate(batch):
                shifts,n = [],[]
                for p in starts[j*2:j*2+2]:
                    end = first+len(p)
                    d,votes = robust(delta[:,first:end],valid[first:end])
                    shifts.append(d)
                    n.append(votes)
                    first = end
                end_error = centre_error = rear = front = np.nan
                if min(n)>=4:
                    trajectory = np.stack([pos[r.piece] for _,pos in reversed(history)])-[r.x,r.y]
                    end_error = np.linalg.norm(shifts[0]-shifts[1],axis=1).max()
                    centre_error = np.linalg.norm(np.array(shifts)-trajectory,axis=2).max()
                    if end_error<=2 and centre_error<=12:
                        rear,front = np.linalg.norm(np.array(shifts)[:,-1],axis=1)*3.6*FPS/(steps*stride*PPM)
                records.append([f,r.track_id,*n,end_error,centre_error,rear,front])
            if first!=len(valid):
                raise ValueError('Incomplete point allocation')
        history.append((now,{r.piece:np.array([r.x,r.y]) for r in data.by_frame[f].itertuples()}))
    return pd.DataFrame(records,columns=KEY+['rear_n','front_n','end_error','centre_error','rear_kmh','front_kmh'])


def checks():
    table = pd.read_csv(folder/'distributed.csv').set_index(KEY)
    for key in ('textures','selected'):
        t = pd.read_csv(folder/f'{key}.csv').set_index(KEY)
        pd.testing.assert_index_equal(t.index.sort_values(),table.index.sort_values())
        table[key] = t.both_kmh
    table['both'] = table[['rear_kmh','front_kmh']].max(axis=1,skipna=False)
    table['central'] = t.flow_kmh
    table['queue'] = t.queue
    table['guard'] = table.both.le(SLOW_KMH-1)&~table.textures.gt(SLOW_KMH)&~table.selected.gt(SLOW_KMH)
    return table


def summary(table):
    both = table.dropna(subset=['central','both'])
    print('Both measurements',len(both))
    print(pd.crosstab(both.central.le(SLOW_KMH),both.both.le(SLOW_KMH)))
    print('Passing guard:',len(both[both.guard]),'worst central:',both[both.guard].central.max())
    print('Guard disagreements',len(both[both.guard & both.central.gt(SLOW_KMH)]))
    q = table[table.queue & table.central.isna()]
    print(q[['rear_n','front_n','end_error','centre_error','rear_kmh','front_kmh','guard']].round(2).to_string())


def export(data,table):
    if table.loc[table.guard,'central'].gt(SLOW_KMH).any():
        raise ValueError('An above-threshold control would qualify')
    groups = pd.read_csv(folder/'spans.csv')
    sizes = pd.read_csv(folder/'endpoints.csv').set_index(KEY)
    flow = pd.read_csv(folder/'measurements.csv').set_index(KEY)
    rows, items, members = [], [], []
    for z,g in zip(data.groups.itertuples(),groups.itertuples(),strict=True):
        f = z.source_frame
        if (f,z.lane,z.ids)!=(g.source_frame,g.lane,g.ids):
            raise ValueError('Group mismatch')
        ids = list(map(int,z.ids.split()))
        keys = [(f,i) for i in ids]
        signals = table.reindex(pd.MultiIndex.from_tuples(keys,names=KEY))
        roof = flow.loc[keys,'flow_kmh']
        other = signals[['textures','selected','both']].max(axis=1)
        conflict = roof.gt(SLOW_KMH)|other.gt(SLOW_KMH)
        fallback = roof.isna()&signals.guard.eq(True)
        ok = ~conflict & (roof.notna()|fallback)
        for i in keys:
            method = ('conflict' if conflict.at[i] else 'distributed' if fallback.at[i] else
                      'centre' if ok.at[i] else 'incomplete')
            members.append((*i,z.lane,method,roof.at[i],signals.both.at[i],other.at[i]))
        status = ('speed conflict' if conflict.any() else 'motion missing' if not ok.all() else
                  g.edge_check if not g.edge_check=='paired' else
                  'distributed' if fallback.any() else 'centre')
        accepted = status in ('distributed','centre')
        starts = ends = np.nan
        if accepted:
            axis = data.lanes[z.lane]
            a,b = sizes.loc[keys[0]],sizes.loc[keys[-1]]
            check,starts,ends = span(axis,z.tail_m,z.head_m,consensus(a.chord,a.rear),
                                     consensus(b.chord,b.front))
            if check!='paired':
                raise ValueError('Corroborated body ends missing')
        row = dict(source_frame=f,time_s=f/FPS,lane=z.lane,ids=z.ids,vehicles=len(ids),
                   near_start=bool(z.near_start),near_end=bool(z.near_end),centre_m=z.span_m,
                   motion_support=int(ok.sum()),edge_check=g.edge_check,status=status,
                   supported=accepted,tail_m=starts,head_m=ends,visible_m=ends-starts)
        rows.append(row)
        if accepted:
            items.append(feature('slow group with image support','LineString',subsection(axis,starts,ends),
                                 **{**row,'ids':ids}))
    q = pd.DataFrame(rows)
    q.to_csv(folder/'checked.csv',index=False,mode='x')
    pd.DataFrame(members,columns=KEY+['lane','support','central_kmh','both_kmh','max_alternate_kmh']).to_csv(
        folder/'members.csv',index=False,mode='x')
    layers = {'checked':items}
    metrics = pd.read_csv(base/'lanes.csv')
    series = []
    for r in metrics.itertuples():
        path = data.lanes[r.lane]
        selected = q[q.source_frame.eq(r.source_frame)&q.lane.eq(r.lane)&q.supported]
        speed = float(r.model_median_kmh) if pd.notna(r.model_median_kmh) else None
        series.append(feature('painted axis','LineString',path,source_frame=r.source_frame,
                    time_s=r.source_frame/FPS,lane=r.lane,link=data.geometry[r.lane].link,
                    axis_m=float(distance(path)[-1]),centres=r.centres,measured=r.measured,
                    median_kmh=speed,slow=r.slow,groups=r.groups,supported_groups=len(selected),
                    longest_visible_m=float(selected.visible_m.max()) if len(selected) else None))
    layers['lane-times'] = series
    for name,items in layers.items():
        doc = json.loads((base/'queues.geojson').read_text())
        doc.update(name=name,features=items)
        with (folder/f'{name}.geojson').open('x') as stream:
            json.dump(doc,stream,separators=(',',':'),allow_nan=False)
    print(q.status.value_counts().to_string())
    print(q[q.supported].groupby('lane').visible_m.agg(['size','max']))
    print(q.nlargest(2,'visible_m').round(3).to_string(index=False))


def run_continuity_support():
    cv2.setNumThreads(2)
    if sys.argv[1]=='collect':
        path = folder/'distributed.csv'
        if path.exists():
            raise FileExistsError(path)
        support_collect(Data()).to_csv(path,index=False,mode='x')
    if sys.argv[1]=='export':
        export(Data(),checks())
    elif sys.argv[1] in ('collect','summary'):
        summary(checks())
    else:
        raise SystemExit('Choose collect, summary or export')


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "continuity_bodies": run_continuity_bodies,
        "continuity_queues": run_continuity_queues,
        "continuity_texture": run_continuity_texture,
        "continuity_support": run_continuity_support,
    })
