"""Measure visible ends of confirmed slow groups, without changing track decisions."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from continuity_source import clips, stride, images, out, pd, np, cv2
from continuity_map import measurements
from east_approach import INBOUND
from approach_views import REPLAY, PPM, W, H, transform, save
from road_metrics import FPS, DWELL_S, SLOW_KMH, subsection, distance
from road_ends_view import marked_tile, CX, PPM as TILE_PPM
from road_draw import BG, INK, GOLD, titles, text
from road_flow import frame_metrics, feature
from road_envelope import box_sizes, image_edges, consensus, KEY
from road_motion_check import motion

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
    from continuity_boxes import repo, check_settings, collapse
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


if __name__=='__main__':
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
