"""Geographic traces and queue checks on the same frozen road geometry."""
import json
import sys

from approach_views import (cal,out as network,TO_EN,transform,REPLAY,PPM,FPS,
                             pd,np,cv2,links,lanes,ll)
from approach_modes import sample,faces
from approach_transfer import road
from approach_assign import paint_link
from road_flow import feature,frame_metrics
from road_metrics import locate,velocity,slow_vehicles,queues,subsection
from continuity_source import primary,stride
from continuity_reviewed import trial
from east_approach import INBOUND

folder = trial/'map'


def layer(name,items):
    data = dict(type='FeatureCollection',name=name,calibration=cal,features=items,
            attribution=json.loads((network/'network.geojson').read_text())['attribution'])
    (folder/f'{name}.geojson').write_text(json.dumps(data,allow_nan=False,separators=(',',':')))


def line_item(q,role,**fields):
    if q.track_id.nunique()!=1 or not q.source_frame.diff().dropna().eq(stride).all():
        raise ValueError('Cannot make an unobserved connection')
    item = feature(role,'LineString',q[['east','north']].values,track_id=int(q.track_id.iloc[0]),
               piece=int(q.piece.iloc[0]),first=int(q.source_frame.iloc[0]),
               last=int(q.source_frame.iloc[-1]),stride=stride,samples=len(q),
               detector_samples=int(q.source.eq('detector').sum()),**fields)
    g = item['geometry']
    if len(q)==1:
        g.update(type='Point',coordinates=g['coordinates'][0])
    return item


def mapped(t,reference):
    t = t.copy()
    t['link'] = ''
    for name,_,p in faces():
        mask = sample(t,p).between(0,1)
        if t.loc[mask,'link'].ne('').any():
            raise ValueError('Ambiguous surveyed links')
        t.loc[mask,'link'] = name
    confirmed = paint_link(reference)
    if confirmed!=INBOUND:
        raise ValueError('Different painted link')
    k = road(t,confirmed)
    k['time_s'] = k.source_frame/FPS
    k[['east','north']] = transform(TO_EN,k[['x','y']].values)
    k[['lon','lat']] = ll(k[['east','north']].values)
    # Link direction is map metadata, not an observed velocity. If the
    # camera evidence contradicts it, suppress the lateral assignment.
    x = k.groupby('piece').x
    delta = x.shift(-3)-x.shift(3)
    k['motion'] = np.select([delta>PPM,delta< -PPM],['E','W'],'uncertain')
    active = k.link.ne('')
    wrong = active & k.motion.ne('uncertain') & k.motion.ne(k.direction)
    k.loc[wrong,['side','where','measured_lane','stream','fringe']] = ''
    k.loc[wrong,'reason'] = 'opposite motion'
    k['state'] = np.select([wrong,active],['direction conflict','corridor'],'unassigned')
    cols = ['link','osm_way','travel','approach','direction']
    main = reference[reference.link.isin(k.loc[active,'link'].unique())][cols].drop_duplicates()
    if main.link.duplicated().any():
        raise ValueError('Inconsistent road reference')
    refs = main.set_index('link')
    k['osm_way'] = k.link.map(refs.osm_way).astype('Int64')
    k['travel'] = k.link.map(refs.travel).fillna('')
    k['approach'] = k.link.map(refs.approach).fillna('')
    if not k.loc[active,'direction'].eq(k.loc[active,'link'].map(refs.direction)).all():
        raise ValueError('Direction mismatch')
    # Broad prior outside the survey is useful for finding a trace, but is
    # not a lane or a binding road assignment. Leave the official link blank.
    k['near_link'] = ''
    for name,a,b in links():
        poly = np.vstack([a,b[::-1]]).astype('float32')
        opts = k[~active]
        inside = [cv2.pointPolygonTest(poly,(p.x,p.y),False)>0 for p in opts.itertuples()]
        eligible = opts.index[inside]
        if k.loc[eligible,'near_link'].ne('').any():
            raise ValueError('Overlapping priors')
        k.loc[eligible,'near_link'] = name
    return k


def measurements(k):
    # As in the original replay, report a queue only on painted lane arcs.
    # Uncertain, slow-looking objects without a moving history do not qualify.
    direction = np.diff(transform(TO_EN,np.array([[0.,0.],[PPM,0.]])),axis=0)[0]
    geometry = locate(k,list(lanes()),{(INBOUND,'in'):(direction,None)})
    types = k.class_name.isin(['car','van','truck','bus'])
    k['queue_type'] = types.groupby(k.track_id).transform('all')
    v,k['speed_basis'] = velocity(k,stride)
    k['speed_kmh'] = np.linalg.norm(v,axis=1)*3.6
    k['slow'] = slow_vehicles(k,geometry,stride)
    return geometry,queues(k,geometry)


def measure(k):
    geometry,groups = measurements(k)
    k['queue'] = False
    items = []
    for z in groups.itertuples():
        members = [int(i) for i in z.ids.split()]
        rows = k.source_frame.eq(z.source_frame)&k.track_id.isin(members)
        if int(rows.sum())!=z.vehicles or not k.loc[rows,'slow'].all():
            raise ValueError('Queue lost a member')
        k.loc[rows,'queue'] = True
        arc = subsection(geometry[z.lane].axis,z.tail_m,z.head_m)
        items.append(feature('slow group','LineString',arc,source_frame=int(z.source_frame),
                     lane=z.lane,ids=members,model_centre_span_m=float(z.span_m),
                     near_start=bool(z.near_start),near_end=bool(z.near_end)))
    groups.rename(columns={'span_m':'model_centre_span_m'}).to_csv(folder/'groups.csv',index=False)
    metrics = frame_metrics(k,geometry,groups).rename(columns={
                  'median_kmh':'model_median_kmh','max_span_m':'model_max_centre_span_m'})
    metrics.to_csv(folder/'lanes.csv',index=False)
    layer('queues',items)
    print('Groups / frames',len(items),groups.source_frame.nunique(),flush=True)


def export(k,entries,moves):
    k['outcome'] = ''
    k['movement'] = ''
    features = []
    for z in moves.itertuples():
        mask = k.piece.eq(z.piece)&k.source_frame.between(z.first,z.last)
        q = k[mask]
        if len(q)!=z.samples:
            raise ValueError('Route changed while mapping')
        k.loc[mask,'movement'] = z.origin+' > '+z.destination
        features.append(line_item(q,'continuous movement',origin=z.origin,destination=z.destination))
    layer('movements',features)
    features = []
    for z in entries.itertuples():
        mask = k.track_id.eq(z.track_id)&k.source_frame.ge(z.upstream)
        k.loc[mask,'outcome'] = z.outcome
        for _,q in k[mask].groupby('piece'):
            features.append(line_item(q,'left entry',outcome=z.outcome))
    layer('entries',features)
    # Do not erase users that first appear inside a survey line. Preserve
    # every sample in CSV and every piece touching the mapped road in GeoJSON.
    k['surveyed'] = k.link.ne('')&k.state.eq('corridor')
    present = k.surveyed|k.near_link.ne('')|k.outcome.ne('')|k.movement.ne('')
    k['shown'] = present.groupby(k.piece).transform('any')
    features = []
    for _,g in k[k.shown].groupby('piece'):
        features.append(line_item(g,'road trace',ids=[int(x) for x in g.observed_id.dropna().unique()]))
    layer('traces',features)
    features = []
    q = k[k.surveyed].copy()
    changes = (q.piece.ne(q.piece.shift())|q.source_frame.diff().ne(stride)|
               q.link.ne(q.link.shift())|q.measured_lane.ne(q.measured_lane.shift())|
               q.basis.ne(q.basis.shift()))
    for _,g in q.groupby(changes.cumsum()):
        z = g.iloc[0]
        features.append(line_item(g,'surveyed segment',link=z.link,osm_way=int(z.osm_way),
                 approach=z.approach,travel=z.travel,direction=z.direction,
                 painted_lane=z.measured_lane or None,basis=z.basis))
    layer('links',features)
    columns = ('source_frame time_s track_id observed_id original_piece piece class_name source '
               'stage case detector_class crop confidence x y lon lat east north state link near_link '
               'direction travel approach motion osm_way surveyed measured_lane side basis reason '
               'queue_type slow queue speed_basis movement outcome shown').split()
    k[columns].to_csv(folder/'positions.csv',index=False,float_format='%.9f')
    print('Traces:',int(k.shown.sum()),'of',len(k),'samples on pieces touching the road.')
    print(k[k.surveyed].groupby('link').agg(positions=('x','size'),frames=('source_frame','nunique'),
       tracks=('track_id','nunique'),painted=('measured_lane',lambda x:x.ne('').sum())).to_string())


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--before-overlap' in sys.argv:
        from continuity_final import trial
        folder = trial/'map'
    elif '--traffic' in sys.argv:
        from continuity_traffic import trial
        folder = trial/'map'
    elif '--result' in sys.argv:
        from continuity_result import trial
        folder = trial/'map'
    if (folder/'positions.csv').exists():
        raise FileExistsError(folder/'positions.csv')
    folder.mkdir(exist_ok=True)
    data = pd.read_csv(trial/f'input-{primary}.csv',low_memory=False)
    moves = pd.read_csv(trial/'movements.csv')
    t = mapped(data,pd.read_csv(REPLAY))
    measure(t)
    export(t,pd.read_csv(trial/'entries.csv'),moves[moves['clip'].eq(primary)])
