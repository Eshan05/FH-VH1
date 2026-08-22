"""Audit lateral movement only on uninterrupted, measured stretches of a track."""
import json
from approach_views import np, pd, base, out, cal, TO_EN, transform, PPM, FPS
from approach_modes import faces
from road_flow import feature

DWELL = .60
BRIDGE = 4.
MIN_ADVANCE = 1.  # working model metres, not an absolute speed threshold


def load():
    k = pd.read_csv(base/'positions.csv',low_memory=False)
    for col in ('link','where','basis','travel'):
        k[col] = k[col].fillna('')
    k = k.sort_values(['piece','source_frame']).reset_index(drop=True)
    stride = int(k.groupby('piece').source_frame.diff().mode().iloc[0])
    return k, stride


def intervals(k, stride, fields):
    stop = k.source_frame.diff().ne(stride) | k.piece.ne(k.piece.shift())
    for field in fields:
        stop |= k[field].ne(k[field].shift())
    for _,g in k.groupby(stop.cumsum(),sort=False):
        yield g


def bouts(g, dwell, stride):
    for q in intervals(g,stride,['where','map_part']):
        if not q['where'].iloc[0]:
            continue
        if (q.source_frame.iloc[-1]-q.source_frame.iloc[0])/FPS>=dwell:
            yield q


def changes(k, stride, dwell=DWELL, extra_guard=0.):
    """Each event has two real endpoints and an observed interior sign reversal."""
    rows = []
    for g in intervals(k[k.interior].copy(),stride,['link','map_part','basis']):
        if extra_guard>0:
            g = g.copy()
            g.loc[g.delta.abs()<extra_guard,'where'] = ''
        stable = list(bouts(g,dwell,stride))
        for p,q in zip(stable,stable[1:]):
            a,b = p.iloc[-1],q.iloc[0]
            if a['where']==b['where']:
                continue
            middle = g[g.source_frame.between(a.source_frame,b.source_frame)]
            d = middle.delta.to_numpy()
            if not np.isfinite(d).all():
                raise ValueError('Missing interior lateral offsets')
            flips = np.flatnonzero(np.diff(d>=0))
            if not len(flips):
                raise ValueError('No sign reversal for opposing assignments')
            # Bracket the last observed reversal into the new side. Do not
            # interpolate a fictitious frame when the centre is at the border.
            left,right = middle.iloc[flips[-1]],middle.iloc[flips[-1]+1]
            duration = (b.source_frame-a.source_frame)/FPS
            metres = b.section_m-a.section_m
            why = ('long ambiguity' if duration>BRIDGE else
                   'no advance' if metres<MIN_ADVANCE else
                   'recrossing' if len(flips)!=1 else 'sustained')
            rows.append(dict(track_id=a.track_id,piece=a.piece,path_id=a.path_id,
                             link=a.link,basis=a.basis,class_name=a.class_name,
                             before=a['where'],after=b['where'],
                             start=p.source_frame.iloc[0],depart=a.source_frame,
                             bracket_lo=left.source_frame,bracket_hi=right.source_frame,
                             arrive=b.source_frame,finish=q.source_frame.iloc[-1],
                             from_u=p.delta.median(),to_u=q.delta.median(),
                             bracket_s=duration,advance_m=metres,reversals=len(flips),status=why))
    return pd.DataFrame(rows)


def gate_end(k, frame, name, inbound, stride):
    q = k.sort_values('source_frame',ascending=not inbound)
    if q.empty or q.source_frame.iloc[0]!=frame or q.link.iloc[0]!=name:
        raise ValueError('Gate frame missing')
    cut = (q.link.ne(name) | q.source_frame.diff().abs().fillna(stride).ne(stride)).cumsum()
    q = q[cut.eq(0)]
    if q.basis.iloc[0]=='':
        return dict(label='',basis='branch',stamp=None,age_s=None)
    v = list(bouts(q.sort_values('source_frame'),DWELL,stride))
    if not v:
        return dict(label='',basis=q.basis.iloc[0],stamp=None,age_s=None)
    r = v[-1].iloc[-1] if inbound else v[0].iloc[0]
    return dict(label=r['where'],basis=r.basis,stamp=int(r.source_frame),
                age_s=abs(r.source_frame-frame)/FPS)


def routes(k, stride):
    m = pd.read_csv(out/'movements.csv')
    visits = []
    for ev in m[m.model.eq('road') & m.counted].itertuples():
        g = k[k.path_id.eq(ev.path_id)]
        q = g[g.source_frame.between(ev.entry_frame,ev.exit_frame)]
        if q.piece.nunique()!=1 or not q.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Discontinuous crossing')
        h = g[g.piece.eq(q.piece.iloc[0])]
        a = gate_end(h[h.source_frame<=ev.entry_frame],ev.entry_frame,ev.origin,True,stride)
        b = gate_end(h[h.source_frame>=ev.exit_frame],ev.exit_frame,ev.destination,False,stride)
        visits.append(dict(track_id=ev.track_id,piece=q.piece.iloc[0],path_id=ev.path_id,
                           origin=ev.origin,destination=ev.destination,movement=ev.movement,
                           entry_frame=ev.entry_frame,exit_frame=ev.exit_frame,
                           **{'in_'+n:v for n,v in a.items()},**{'out_'+n:v for n,v in b.items()}))
    visits = pd.DataFrame(visits)
    for col in ('in_stamp','out_stamp'):
        visits[col] = visits[col].astype('Int64')
    return visits


def metrics(k):
    frames = np.sort(k.source_frame.unique())
    summaries = []
    for (name,basis),g in k[k.basis.ne('')].groupby(['link','basis']):
        for label in ['median','outer','']:
            q = g[g['where'].eq(label)]
            counts = q.groupby('source_frame').size().reindex(frames,fill_value=0)
            for stamp,n in counts.items():
                summaries.append([stamp,name,basis,label or 'unassigned',n])
    return pd.DataFrame(summaries,columns='source_frame link basis label observations'.split())


def layers(k, stride, events):
    modes = pd.read_csv(base/'modes.csv').set_index('link')
    original = json.loads((out/'network.geojson').read_text())
    items = [f for f in original['features'] if f['properties']['role'] in
             ('lane','lane axis','side approach','desire line')]
    def support(link,part,side):
        p = k[k.link.eq(link) & k.map_part.eq(part) & k['where'].eq(side)]
        return dict(samples=len(p),tracks=int(p.track_id.nunique()))
    cap = pd.read_csv(base/'cap.csv')
    for (link,part),p in cap.groupby(['link','part']):
        # The extension remains a separate measurement. No bridge to the
        # prior polygon is implied across either independently guarded cap.
        for side,l,r in [('median','near','split'),('outer','split','rim')]:
            start = p[['x',l]].values
            ring = np.vstack([start,p[['x',r]].values[::-1],start[:1]])
            items.append(feature('paint extension','Polygon',transform(TO_EN,ring),
                                 link=link,part=int(part),basis='paint end',lane=side,
                                 **support(link,part,side)))
    for link,part,face in faces():
        if k.loc[k.link.eq(link),'basis'].eq('paint').any():
            continue
        vote = modes.loc[link]
        basis = 'streams' if vote.supported else 'geometry'
        split = float(vote.split) if vote.supported else .5
        x = face.x.to_numpy()
        a,b = face.median_y.to_numpy(),face.edge_y.to_numpy()
        def points(u):
            return transform(TO_EN,np.column_stack([x,a+(b-a)*u]))
        tags = dict(link=link,basis=basis,part=int(part))
        items.append(feature('reference split','LineString',points(split),**tags))
        for side,low,high in [('median',0.,split),('outer',split,1.)]:
            p = points(low)
            ring = np.vstack([p,points(high)[::-1],p[:1]])
            items.append(feature('unmarked band','Polygon',ring,side=side,**tags,
                                 **support(link,part,side)))
            if vote.supported:
                u = vote.low if side=='median' else vote.high
                line = points(u)
                if link.endswith('-W'):
                    line = line[::-1]
                items.append(feature('stream axis','LineString',line,side=side,**tags))
    for e in events.itertuples():
        q = k[k.piece.eq(e.piece)&k.source_frame.between(e.start,e.finish)]
        if not q.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Event would cross a gap')
        tags = {n:v for n,v in e._asdict().items() if n!='Index'}
        items.append(feature('lateral observation','LineString',transform(TO_EN,q[['x','y']]),**tags))
    for q in intervals(k[k['where'].ne('')],stride,['link','map_part','where']):
        r = q.iloc[0]
        tags = dict(link=r.link,part=int(r.map_part),basis=r.basis,side=r['where'],
                    track_id=int(r.track_id),piece=int(r.piece),first_frame=int(r.source_frame),
                    last_frame=int(q.source_frame.iloc[-1]),stride=stride)
        xy = transform(TO_EN,q[['x','y']])
        if len(q)==1:
            # Preserve isolated observations as points, never fabricated lines.
            item = feature('assigned centre','Point',xy,**tags)
            item['geometry']['coordinates'] = item['geometry']['coordinates'][0]
            items.append(item)
        else:
            items.append(feature('assigned path','LineString',xy,**tags))
    layer = dict(type='FeatureCollection',calibration=cal,name='approach paths',
                 attribution=original['attribution'],features=items)
    (base/'approaches.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))


def main():
    k, stride = load()
    events = changes(k,stride)
    events.to_csv(base/'changes.csv',index=False,float_format='%.5f')
    print(events[['track_id','before','after','depart','bracket_lo','arrive','from_u','to_u','reversals','status']].round(3).to_string(index=False))
    tests = []
    for seconds, floor in [(.4,0),(.6,0),(1.,0),(.6,.10),(.6,.12)]:
        study = changes(k,stride,seconds,floor)
        for basis in ('paint','paint end','streams','geometry'):
            good = study[study.status.eq('sustained') & study.basis.eq(basis)] if len(study) else study
            ids = ' '.join(map(str,good.track_id)) if len(good) else ''
            tests.append([seconds,floor,basis,len(good),ids])
    pd.DataFrame(tests,columns='dwell_s extra_guard basis count ids'.split()).to_csv(
        base/'change-sensitivity.csv',index=False)
    r = routes(k,stride)
    r.to_csv(base/'gate-context.csv',index=False,float_format='%.4f')
    print('Gate context',pd.crosstab(r.in_label.ne(''),r.out_label.ne('')))
    metrics(k).to_csv(base/'counts.csv',index=False)
    layers(k,stride,events)


if __name__=='__main__':
    main()
