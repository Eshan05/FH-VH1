"""Continuity render. See README.md for study names."""

import sys
import json
from continuity_base import pd, np, cv2, clips, out, stride, images, window, save, control, primary
from east_routes import outer, section, INBOUND, OUTBOUND, movie, clock, BG, INK, LIGHT, DARK, GOLD, MINT, LILAC, titles, text, line, pixels, FPS
from continuity_evidence import reviewed_trial as trial
from approach_views import cal, out as network, TO_EN, transform, REPLAY, PPM, links, lanes, ll, S, en
from approach_rules import sample, faces, paint_link
from approach_transfer import road
from road_studies import feature, frame_metrics
from road_metrics import locate, velocity, slow_vehicles, queues, subsection
from collections import defaultdict

# --- continuity_film ---
# Source playback of a complete left-to-right chain, including every gap.


W,H = 1504,820
OLD = [GOLD,(246,161,119),LILAC,(111,147,251)]
BLUE = (255,207,112)
SOFT = (72,66,57)


def ring(pic,p,r,col):
    xy = tuple(p)
    cv2.circle(pic,xy,r,DARK,6,16)
    cv2.circle(pic,xy,r,col,3,16)


def play(frames,clip,draw,dest,preview=False):
    job = None if preview else movie(dest,W,H,stride)
    try:
        for f,raw in images(frames):
            mat = clip.matrix(f)
            img = draw(f,raw,mat)
            if preview:
                save(dest.with_name(f'{dest.stem}-{f}.jpg'),img)
            else:
                job.stdin.write(img.tobytes())
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Video encoding failed')


def segmented(t):
    # The piece is recomputed to make drawing a line across lost time impossible.
    v = t.sort_values(['track_id','source_frame']).copy()
    v['part'] = (v.track_id.ne(v.track_id.shift())|v.source_frame.diff().ne(stride)).cumsum()
    return v


def trails(img,mat,df,f,palette,extent=None):
    t = df[df.source_frame<=f]
    if extent is not None:
        t = t[t.source_frame>=f-stride*extent]
    for _,g in t.groupby('part'):
        pts = pixels(mat,g[['x','y']].values)
        color = palette[g.track_id.iat[0]]
        if len(pts)>1:
            line(img,pts,color,2)
        elif len(pts):
            cv2.circle(img,tuple(pts[-1]),2,color,-1,16)


def camera(g,frames):
    # Only the camera crop is interpolated, never a point or an ID.
    return (g.set_index('source_frame')[['x','y']].reindex(frames).interpolate()
              .bfill().rolling(7,center=True,min_periods=1).mean())


class Rider:
    def __init__(self,folder):
        self.clip = next(clips('main'))
        self.folder = folder
        t = pd.read_csv(folder/f'input-{self.clip.name}.csv',low_memory=False)
        candidates = pd.DataFrame(outer(t)).dropna().query('kind=="motorcycle"')
        if len(candidates)!=1:
            raise ValueError('Choose the example explicitly if multiple riders cross both sections')
        tag = self.tag = int(candidates.track_id.iloc[0])
        self.seq = segmented(t[t.track_id.eq(tag)])
        original = control(self.clip,'original')
        ids = self.seq.observed_id.dropna().unique()
        self.before = segmented(original[original.track_id.isin(ids)])
        self.colors = dict(zip(ids,OLD,strict=True))
        self.frames = list(range(int(self.seq.source_frame.min()),int(self.seq.source_frame.max())+1,stride))
        self.cam = camera(self.seq,self.frames)
        self.over = window(0,-68,.5)
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.total = len(self.frames)

    def film(self,f,raw,mat):
        board = np.full((H,W,3),BG,'uint8')
        overview = board[68:288,:]
        overview[:] = cv2.warpPerspective(raw,self.over@mat,(W,220),borderValue=BG)
        tags = [text(24,32,'Eastbound    /    One motorcycle across both survey lines',29,INK,bold=True),
                text(W-23,32,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm')]
        for p,where in zip(self.probes,['Left entry','Far exit']):
            a,b = pixels(self.over,[[p.x,p.median_y],[p.x,p.edge_y]])
            cv2.line(overview,tuple(a),tuple(b),GOLD,2,16)
            tags.append(text(int(a[0]),317,where,20,GOLD,'mm',True))
        trails(overview,self.over,self.seq,f,{self.tag:MINT})
        cur = self.seq[self.seq.source_frame.eq(f)]
        prev = self.before[self.before.source_frame.eq(f)]
        if len(cur):
            p = pixels(self.over,cur[['x','y']].values)[0]
            ring(overview,p,10,MINT)
        tags.append(text(W//2,317,'Survey lines mark the measured sections, not the camera boundaries',19,LIGHT,'mm'))
        cx,cy = self.cam.loc[f,['x','y']]
        scale = 2.57
        frame = window(cx-372/scale,cy-152/scale,scale)
        crop = cv2.warpPerspective(raw,frame@mat,(744,304),flags=cv2.INTER_CUBIC,borderValue=BG)
        for x,t,at,palette,title,color in [(0,self.before,prev,self.colors,'Original IDs',GOLD),
                (760,self.seq,cur,{self.tag:MINT},'Linked ID',MINT)]:
            pic = board[409:713,x:x+744]
            pic[:] = crop
            trails(pic,frame,t,f,palette,12)
            # Leave the source visible under the rings, including overlaps.
            mask = np.zeros(pic.shape[:2],np.uint8)
            for j,z in enumerate(at.itertuples()):
                pt = pixels(frame,[[z.x,z.y]])[0]
                cv2.circle(mask,tuple(pt),40+9*j,255,-1)
            cv2.copyTo(crop,mask,pic)
            detail = []
            for j,z in enumerate(at.itertuples()):
                pt = pixels(frame,[[z.x,z.y]])[0]
                shade = palette[z.track_id]
                ring(pic,pt,40+9*j,shade)
                detail.append(str(z.track_id))
            desc = '  +  '.join(detail) if detail else 'No observation'
            tone = palette[at.track_id.iloc[0]] if len(at)==1 else INK
            tags.extend([text(x+21,375,title,25,color,bold=True),text(x+721,375,desc,25,tone,'rm',True)])
        tags.append(text(23,748,'Identity over time',21,LIGHT))
        tags.append(text(W-24,748,f'{len(self.seq)} of {self.total} samples present    /    no positions drawn across gaps',
                         21,INK,'rm'))
        for t,c,height in [(self.before,self.colors,780),(self.seq,{self.tag:MINT},796)]:
            for _,p in t.groupby('part'):
                bins = (p.source_frame.to_numpy()[[0,-1]]-self.frames[0])/stride+[0,1]
                x0,x1 = np.rint(24+(W-48)*bins/self.total).astype(int)
                board[height-4:height+4,x0:x1] = c[p.track_id.iloc[0]]
        x = int(24+(W-48)*((f-self.frames[0])/stride+.5)/self.total)
        cv2.line(board,(x,769),(x,807),DARK,5)
        cv2.line(board,(x,769),(x,807),INK,2)
        titles(board,tags)
        return board


def run_continuity_film():
    cv2.setNumThreads(2)
    folder = out/sys.argv[1]
    s = Rider(folder)
    preview = '--preview' in sys.argv
    picks = [s.frames[10],s.frames[17],s.frames[121],s.frames[164],s.frames[-4]]
    play(picks if preview else s.frames,s.clip,s.film,folder/'rider.mp4',preview)


# --- continuity_cases ---
# Follow the original left-line cohort; never use evaluation marks for tracking.


FAIL = (118, 151, 255)
LABELS = {'same':'Same ID', 'different':'Other ID', 'unlabelled':'Obscured', 'missing':'No match'}


def at_line(t,entries):
    q = entries[['track_id','upstream','last','outcome']].merge(
        t[['source_frame','track_id','x','y']],left_on=['upstream','track_id'],
        right_on=['source_frame','track_id'],validate='one_to_many')
    if len(q)!=len(entries) or q.track_id.duplicated().any():
        raise ValueError('A line crossing lost its timed observation')
    return q.drop(columns='source_frame')


def crosswalk(before,after,entries=None):
    # Match physical observations on the original upstream frame, not track
    # numbers. Multiple old labels may map to the same new crossing.
    b = at_line(before,pd.read_csv(out.parent/'entrants.csv'))
    a = at_line(after,pd.read_csv(trial/'entries.csv') if entries is None else entries)
    pairs = b.merge(a,on='upstream',suffixes=('_old','_new'))
    pairs['error_px'] = np.hypot(pairs.x_old-pairs.x_new,pairs.y_old-pairs.y_new)
    result = pairs[pairs.error_px.le(12)].copy()
    if (len(result)!=len(b) or result.track_id_old.duplicated().any() or
            set(result.track_id_new)!=set(a.track_id)):
        raise ValueError('Unmatched or ambiguous entry; review the line crossings')
    count = result.groupby('track_id_new').size()
    result['old_labels'] = result.track_id_new.map(count)
    return result.sort_values(['upstream','track_id_old']).reset_index(drop=True)


def cases(location=None):
    location = trial if location is None else location
    clip = next(clips('main'))
    old = clip.original()
    new = pd.read_csv(location/f'input-{primary}.csv',low_memory=False)
    ids = crosswalk(old,new,pd.read_csv(location/'entries.csv'))
    references = pd.read_csv(location/'landmarks.csv')
    checks = references[references.tol.eq(12)&references.group.eq('stops')].copy()
    checks['original'] = checks['case'].astype(int)
    start = ids[ids.outcome_old.eq('ends early')].sort_values('last_old')
    if set(start.track_id_old)!=set(checks.original):
        raise ValueError('Incomplete break review')
    study = []
    offset = 0
    for i,z in enumerate(start.itertuples(),1):
        marks = checks[checks.original.eq(z.track_id_old)].sort_values('index')
        if not marks.seed.eq(z.track_id_new).all() or not marks['index'].tolist()==[0,1,3,5]:
            raise ValueError('Checkpoint identity disagrees with the crossing')
        b = segmented(old[old.track_id.eq(z.track_id_old)&old.source_frame.ge(z.upstream)])
        a = segmented(new[new.track_id.eq(z.track_id_new)&new.source_frame.ge(z.upstream)])
        lo = max(z.upstream,z.last_old-10*stride)
        hi = min(clip.frames[-1],marks.frame.max()+3*stride)
        frames = list(range(lo,hi+1,stride))
        visible = marks[marks['index'].ne(0)&marks.status.ne('unlabelled')]
        chapter = dict(number=i,start_s=offset*stride/FPS,offset=offset,samples=len(frames),
                       first=lo,last=hi,original=z.track_id_old,reviewed=z.track_id_new,
                       observed=visible.status.eq('same').sum(),visible=len(visible),
                       gap_free=visible.continuous.sum(),appearance=marks.kind.iloc[0])
        # Interpolate the framing between hard-to-find landmarks only. No
        # interpolated location is shown or sent to the trajectory exporter.
        lead = b[b.source_frame.lt(marks.frame.min())][['source_frame','x','y']]
        guide = pd.concat([lead.rename(columns={'source_frame':'frame'}),
                         marks[['frame','x','y']].dropna()]).sort_values('frame')
        cam = pd.DataFrame({c:np.interp(frames,guide.frame,guide[c]) for c in ['x','y']},
                           index=frames).rolling(3,center=True,min_periods=1).mean()
        study.append((chapter,frames,z,marks,cam,b,a))
        offset += len(frames)
    return clip,ids,study


def render(f,raw,mat,scene,total):
    chapter,_,z,marks,cam,b,a = scene
    board = np.full((H,W,3),BG,'uint8')
    name = chapter['appearance'].split(' (')[0]
    name = name.replace('tailgating','behind')
    if b.class_name.iloc[0]=='motorcycle':
        name = 'Motorcycle: '+name
    name = name[0].upper()+name[1:]
    tags = [text(22,32,f"{chapter['number']:02d}  /  {total}       {name}",27,INK,bold=True),
            text(W-23,32,f'Baner Road    /    {clock(f)}    /    Frame {f}',21,LIGHT,'rm')]
    over = window(0,-10,.81)
    wide = board[67:274]
    wide[:] = cv2.warpPerspective(raw,over@mat,(W,len(wide)),borderValue=BG)
    cx,cy = cam.loc[f]
    mag = 2.45
    cropbox = window(cx-372/mag,cy-152/mag,mag)
    rawcrop = cv2.warpPerspective(raw,cropbox@mat,(744,304),flags=cv2.INTER_CUBIC,borderValue=BG)
    l,r = pixels(over@np.linalg.inv(cropbox),[[0,0],[743,303]])
    cv2.rectangle(wide,tuple(l),tuple(r),DARK,4,16)
    cv2.rectangle(wide,tuple(l),tuple(r),INK,2,16)
    for x,track,label,color in [(0,b,'Original entry',GOLD),(760,a,'Reviewed entry',MINT)]:
        ident = int(track.track_id.iloc[0])
        pic = board[344:648,x:x+744]
        pic[:] = rawcrop
        trails(pic,cropbox,track,f,{ident:color},12)
        cur = track[track.source_frame.eq(f)]
        desc,tone = 'ID absent',LIGHT
        if len(cur)==1:
            v = cur.iloc[0]
            p = pixels(cropbox,[[v.x,v.y]])[0]
            if not (0<=p[0]<744 and 0<=p[1]<304):
                raise ValueError(f'{ident} outside crop at {f}')
            mask = np.zeros(pic.shape[:2],np.uint8)
            radius = 40 if v.class_name=='motorcycle' else 63
            cv2.circle(mask,tuple(p),radius,255,-1)
            cv2.copyTo(rawcrop,mask,pic)
            ring(pic,p,radius,color)
            desc = 'Fresh detection' if v.get('source')=='detector' else 'Observed'
            if v.get('stage')=='series':
                desc = 'Cached detection'
            elif v.get('stage')=='views':
                desc = 'Multi-view detection'
            tone = color
        tags += [text(x+22,308,f'{label}    #{ident}',25,color,bold=True),
                 text(x+722,308,desc,22,tone,'rm')]
    elapsed = (f-z.last_old)/FPS
    txt = 'Last original sample' if f==z.last_old else f'{elapsed:+.1f} s from last original sample'
    tags.append(text(23,686,txt,22,INK,bold=True))
    extra = f'{z.old_labels} original labels on one entry' if z.old_labels>1 else 'Same source frame on both sides'
    tags.append(text(W-23,686,extra+'     /     No positions interpolated',20,LIGHT,'rm'))
    tags.extend(checkpoint_labels(board,marks,f))
    titles(board,tags)
    return board


def checkpoint_labels(board,marks,f):
    tags = []
    for j,r in enumerate(marks.iloc[1:].itertuples()):
        left = 24+j*492
        seen = f>=r.frame
        tone = (MINT if r.status=='same' else LIGHT if r.status=='unlabelled' else FAIL) if seen else LIGHT
        desc = LABELS[r.status] if seen else 'Pending'
        if seen and r.status=='same':
            desc += '  /  continuous' if r.continuous else '  /  gaps'
        board[721:724,left:left+463] = tone if seen else (60,57,49)
        tags += [text(left,764,f'+{r.index} s',23,INK,bold=True),
                 text(left+454,764,desc,22,tone,'rm',True)]
    return tags


def run(preview):
    clip,ids,study = cases()
    dest = trial/'cases.mp4'
    job = None if preview else movie(dest,W,H,stride)
    try:
        for scene in study:
            chapter,frames,z,marks = scene[:4]
            if preview:
                frames = [z.last_old,marks.frame.iloc[1],frames[-1]]
            for f,img in images(frames):
                board = render(f,img,clip.matrix(f),scene,len(study))
                if preview:
                    if f==marks.frame.iloc[1]:
                        save(trial/f'case-{z.track_id_old}.jpg',board)
                else:
                    job.stdin.write(board.tobytes())
            print(chapter['number'],z.track_id_old,'->',z.track_id_new,chapter['observed'],
                  'of',chapter['visible'],flush=True)
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Video encoding failed')
    if not preview:
        if (trial/'crosswalk.csv').exists():
            pd.testing.assert_frame_equal(ids,pd.read_csv(trial/'crosswalk.csv'),atol=1e-7,rtol=0)
        else:
            ids.to_csv(trial/'crosswalk.csv',index=False)
        pd.DataFrame([s[0] for s in study]).to_csv(trial/'chapters.csv',index=False)


def run_continuity_cases():
    cv2.setNumThreads(2)
    if '--traffic' in sys.argv:
        trial = out/'traffic'
    elif '--result' in sys.argv:
        trial = out/'result'
    run('--preview' in sys.argv)


# --- continuity_map ---
# Geographic traces and queue checks on the same frozen road geometry.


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


def run_continuity_map():
    cv2.setNumThreads(2)
    if '--before-overlap' in sys.argv:
        from continuity_evidence import trial
        folder = trial/'map'
    elif '--traffic' in sys.argv:
        from continuity_evidence import traffic_trial as trial
        folder = trial/'map'
    elif '--result' in sys.argv:
        from continuity_evidence import result_trial as trial
        folder = trial/'map'
    if (folder/'positions.csv').exists():
        raise FileExistsError(folder/'positions.csv')
    folder.mkdir(exist_ok=True)
    data = pd.read_csv(trial/f'input-{primary}.csv',low_memory=False)
    moves = pd.read_csv(trial/'movements.csv')
    t = mapped(data,pd.read_csv(REPLAY))
    measure(t)
    export(t,pd.read_csv(trial/'entries.csv'),moves[moves['clip'].eq(primary)])


# --- continuity_overview ---
# Full road at source time: all on the approach, entry cohort, and measured map.


OVERVIEW_W,OVERVIEW_H = 1600,1000
WEAK = (185,165,150)
OVERVIEW_BLUE = (255,193,88)


def visible(mat,t,width,height):
    points = pixels(mat,t[['x','y']].values)
    if np.any((points<0)|(points>=[width,height])):
        raise ValueError('Centre outside view')
    return points


class Overlay:
    def __init__(self,t,mat,w,h):
        self.now = defaultdict(list)
        self.paths = []
        for _,g in t.groupby('piece'):
            cut = (g.source_frame.diff()!=stride).cumsum()
            for _,run in g.groupby(cut):
                pos = visible(mat,run,w,h)
                for i,r in enumerate(run.itertuples()):
                    self.now[r.source_frame].append((pos,i,r))
                self.paths.append(pos)

    def draw(self,pic,f,colour,n=13,small=False):
        now = self.now[f]
        for path,i,r in now:
            if i:
                line(pic,path[max(0,i-n):i+1],colour(r),2 if small else 3)
        for path,i,r in now:
            pt = tuple(path[i])
            size = 4 if small else 5
            cv2.circle(pic,pt,size+2,DARK,-1,16)
            cv2.circle(pic,pt,size,colour(r),-1,16)
            if r.source=='detector':
                cv2.circle(pic,pt,size+5,INK,2,16)
        return len(now)


class Show:
    def __init__(self,location=None):
        location = folder if location is None else location
        self.c = next(clips('main'))
        self.close = window(0,16)
        self.whole = window(-80,-104,.5)
        self.geo = window(-80,-111,.5)
        t = pd.read_csv(location/'positions.csv',low_memory=False)
        scope = t.surveyed & t.link.eq(INBOUND)
        self.all = Overlay(t[scope],self.close,OVERVIEW_W,211)
        self.from_left = Overlay(t[t.outcome.notna()],self.whole,OVERVIEW_W,232)
        self.n = t[t.outcome.notna()].track_id.nunique()
        self.allmap = Overlay(t[t.surveyed|t.movement.notna()],self.geo,OVERVIEW_W,238)
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.base = np.full((238,OVERVIEW_W,3),(32,30,26),'uint8')
        for name,a,b in links():
            ring = pixels(self.geo,np.vstack([a,b[::-1]]))
            cv2.fillPoly(self.base,[ring],(51,48,43),16)
            cv2.polylines(self.base,[ring],True,(88,81,72),1,16)
        for _,a,b in lanes():
            ring = pixels(self.geo@S,np.vstack([a,b[::-1]]))
            cv2.polylines(self.base,[ring],True,(141,150,147),1,16)
        for u in json.loads((location/'movements.geojson').read_text())['features']:
            pts = pixels(self.geo@S,en(u['geometry']['coordinates']))
            cv2.polylines(self.base,[pts],False,(49,66,60),1,16)
        self.groups = defaultdict(list)
        for r in json.loads((location/'queues.geojson').read_text())['features']:
            pts = pixels(self.geo@S,en(r['geometry']['coordinates']))
            self.groups[r['properties']['source_frame']].append(pts)

    def frame(self,f,img):
        pic = np.full((OVERVIEW_H,OVERVIEW_W,3),BG,'uint8')
        m = self.c.matrix(f)
        view,wide,mapview = pic[62:273],pic[335:567],pic[629:867]
        for frame,mat,probes in [(view,self.close,self.probes[:1]),(wide,self.whole,self.probes)]:
            frame[:] = cv2.warpPerspective(img,mat@m,(OVERVIEW_W,len(frame)),borderValue=BG)
            for z in probes:
                line(frame,pixels(mat,[[z.x,z.edge_y],[z.x,z.median_y]]),INK,2)
        top = self.all.draw(view,f,lambda r:MINT if pd.notna(r.outcome) else OVERVIEW_BLUE)
        middle = self.from_left.draw(wide,f,lambda r:MINT,20,True)
        mapview[:] = self.base
        total = self.allmap.draw(mapview,f,
                  lambda r:MINT if pd.notna(r.outcome) else OVERVIEW_BLUE,13,True)
        for pts in self.groups[f]:
            line(mapview,pts,GOLD,4)
            for xy in pts[[0,-1]]:
                cv2.circle(mapview,tuple(xy),4,GOLD,-1,16)
        labels = [text(24,30,'Left approach    /    Eastbound',29,INK,bold=True),
                  text(OVERVIEW_W-22,30,f'{top} assigned here      /      {clock(f)}      /      Frame {f}',23,LIGHT,'rm'),
                  text(24,304,f'Full road    /    {self.n} IDs from the left entry line',25,INK,bold=True),
                  text(OVERVIEW_W-22,304,f'{middle} present now',22,MINT,'rm'),
                  text(24,597,'Road geometry    /    All surveyed links and continuous crossings',25,INK,bold=True),
                  text(OVERVIEW_W-22,597,f'{total} positions now',22,LIGHT,'rm'),
                  text(47,907,'Left-line entrants',23,MINT,bold=True),
                  text(383,907,'Other tracks',23,OVERVIEW_BLUE,bold=True),
                  text(715,907,'Added detector sample',23,INK,bold=True),
                  text(1130,907,'Slow groups on painted lanes',23,GOLD,bold=True),
                  text(24,959,'Same camera and clock throughout. Trails stop at missing samples. Group spans run from centre to centre.',22,LIGHT)]
        for x,colour in [(26,MINT),(360,OVERVIEW_BLUE),(691,INK)]:
            cv2.circle(pic,(x,907),8,colour,2 if colour==INK else -1,16)
        cv2.line(pic,(1094,907),(1115,907),GOLD,5,16)
        titles(pic,labels)
        return pic


def run_continuity_overview():
    cv2.setNumThreads(2)
    if '--traffic' in sys.argv:
        from continuity_evidence import traffic_trial as trial
        folder = trial/'map'
    elif '--result' in sys.argv:
        from continuity_evidence import result_trial as trial
        folder = trial/'map'
    display = Show()
    preview = '--preview' in sys.argv
    frames = display.c.frames
    picks = [frames[0],frames[104],frames[191],frames[-1]]
    movie_out = None if preview else movie(trial/'road.mp4',OVERVIEW_W,OVERVIEW_H,stride)
    try:
        for f,img in images(picks if preview else frames):
            board = display.frame(f,img)
            if preview:
                save(trial/f'road-{f}.jpg',board)
            else:
                movie_out.stdin.write(board.tobytes())
    finally:
        if movie_out:
            movie_out.stdin.close()
            if movie_out.wait():
                raise RuntimeError('Failed to encode')


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "continuity_film": run_continuity_film,
        "continuity_cases": run_continuity_cases,
        "continuity_map": run_continuity_map,
        "continuity_overview": run_continuity_overview,
    })
