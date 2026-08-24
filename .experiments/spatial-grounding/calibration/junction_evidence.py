"""Junction evidence. See README.md for study names."""

from collections import Counter, defaultdict
import json
import sys
from approach_pulse import repo, link, join
from approach_transfer import project, road
from approach_views import register, REPLAY, PULSE, FIND, observations, links
from approach_rules import paint_link, match, TOL
from junction_geometry import cv2, images, plane, ticks, base, np, pd, FPS, save, dest, cross_sections, qualified, MODELS, A, without_window, layout, WINDOWS, original, out, PPM, line, cal, flow_points, continue_flow, displacement, S, T, transform, box, stabilization
from pathlib import Path
from approach_routes import intervals, DWELL, width_prior
from road_base import INK, LIGHT, TURNS, GOLD, BG, titles, text
from dataclasses import dataclass
from road_metrics import distance, along, medoid

# --- junction_transfer ---
# Fresh, disjoint video slices. No training or endpoint scoring in collection.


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


def run_junction_transfer():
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


# --- junction_boxes ---
# Isolate cross-class duplicates using the very same detector output and FastTracker.


trial = dest/'box-check'
FOUR_WHEELS = {2,4,5,6}


def boxes_windows():
    for folder,clips in [(extra,schedule()),(stress,challenge),(returns,turns)]:
        for clip,seq in clips.items():
            yield folder,clip,seq


def collapse(a):
    runs = defaultdict(list)
    for i,row in enumerate(a):
        runs[tuple(row[:4])].append(i)
    keep = np.ones(len(a),bool)
    audit = []
    for idx in runs.values():
        if len(idx)<2:
            continue
        c = {int(a[i,5]) for i in idx}
        if len(c)<2 or not c<=FOUR_WHEELS:
            continue
        win = max(idx,key=lambda i:a[i,4])
        keep[idx] = False
        keep[win] = True
        audit.append([*a[win,:4],int(a[win,5]),a[win,4],len(idx)-1,max(a[i,4] for i in idx if i!=win)])
    return a[keep],audit


def run():
    import torch
    from video_intelligence import l1
    torch.set_num_threads(2)
    cfg = json.loads((repo/'artifacts/pybench/trtIntersection120/summary.json').read_text())['config']
    if cfg['tracker']!='fasttrack' or cfg['stride']!=stride:
        raise ValueError('Incompatible cache')
    # This tracker does not use image appearance. Verify it reproduces every
    # class, ID and centre before accepting the null-image control.
    image = np.zeros((2160,3840,3),np.uint8)
    trial.mkdir(exist_ok=True)
    groups,summary,changed = [],[],[]
    for folder,clip,seq in boxes_windows():
        expected = pd.read_csv(folder/'tracks.csv')
        expected = expected[expected['clip']==clip].reset_index(drop=True)
        cached = {f:np.load(folder/f'{f}.npy') for f in seq}
        for reduce in [False,True]:
            tracker = l1.make_tracker(cfg['tracker'],cfg['track_high_confidence'],cfg['confidence'],
                                      cfg['track_buffer'],cfg['device'])
            classes,ids,rows = defaultdict(Counter),{},[]
            for f,a in cached.items():
                if reduce:
                    a,duplicates = collapse(a)
                    groups.extend([clip,f,*v] for v in duplicates)
                for row in advance(l1,tracker,classes,ids,image,a):
                    rows.append([clip,f,*row])
            t = pd.DataFrame(rows,columns=expected.columns)
            if not reduce:
                pd.testing.assert_frame_equal(t,expected,rtol=0,atol=1.e-8)
            else:
                changed.append(t)
            counts = t[t.class_name.isin(['car','van','bus','truck'])]
            summary.append([clip,reduce,len(seq),sum(len(a) for a in cached.values()),
                            len(t),len(counts),counts.track_id.nunique()])
            print(*summary[-1],flush=True)
    pd.concat(changed).to_csv(trial/'tracks.csv',index=False)
    pd.DataFrame(groups,columns='clip frame x1 y1 x2 y2 class_id best removed next_score'.split()).to_csv(
        trial/'identical.csv',index=False)
    pd.DataFrame(summary,columns='clip dedup frames raw updates four_wheel_updates four_wheel_ids'.split()).to_csv(
        trial/'replay.csv',index=False)


def run_junction_boxes():
    run()


# --- junction_checks ---
# Score pre-marked source images on new, time-disjoint pieces. No fitting here.


MARKS = Path(__file__).with_name('junction_marks.csv')
LABELS = {'m':'median','o':'outer','n':'NW half','s':'SE half'}
RESULTS = ['agree','withheld','missing','wrong arm','opposite']


def prior(k):
    ok = pd.Series(False,index=k.index)
    for g in intervals(k[k['where'].ne('')],stride,['link','map_part','where']):
        if (g.source_frame.iloc[-1]-g.source_frame.iloc[0])/FPS>=DWELL:
            ok.loc[g.index] = True
    return ok


def spread(k,obs,windows):
    # Do not let a single valid window label the rest of its piece.
    keys = ['piece','source_frame']
    by = pd.MultiIndex.from_frame(k[keys])
    votes = {}
    for r in windows.itertuples():
        for f in range(r.first,r.last+1,stride):
            key = (r.piece,f)
            value = (r.link,r.label,r.end)
            if votes.setdefault(key,value)!=value:
                raise ValueError('Conflicting windows')
    out = pd.DataFrame([votes.get(z,('','','')) for z in by],index=k.index,
                       columns=['gate_arm','gate_side','gate_direction'])
    if not out.loc[out.gate_arm.ne('')].index.isin(obs.index).all():
        raise ValueError('Filled a gap')
    return out


def answers(k,mode):
    use = k['where'].ne('') if mode=='primary point' else prior(k)
    t = k.copy()
    t['answer'] = t['where'].where(use,'')
    t['arm'] = t.link.where(use,'')
    t['support'] = t.basis.where(use,'')
    if mode in MODELS:
        obs = cross_sections(k,mode)
        windows = qualified(obs,stride)
        g = spread(k,obs,windows)
        t = t.join(g)
        different = use&g.gate_side.ne('')&((g.gate_side!=t.answer)|(g.gate_arm!=t.arm))
        if different.any():
            raise ValueError('Primary contradiction, do not merge')
        new = ~use&g.gate_side.ne('')
        t.loc[new,'answer'] = g.gate_side
        t.loc[new,'arm'] = g.gate_arm
        t.loc[new,'support'] = np.where(g.gate_arm[new].eq(A),'mouth','approach side')
    return t


def checks(m,k,method,tol):
    r = match(m,k,tol).reset_index(drop=True)
    v = k.reindex(r.match).reset_index(drop=True)
    r['method'] = method
    r['tolerance'] = tol
    r['track_id'] = v.track_id.astype('Int64')
    r['piece'] = v.piece.astype('Int64')
    r['answer'],r['arm'],r['support'] = v.answer.fillna(''),v.arm,v.support
    r['result'] = np.select([r.match.eq(-1),r.answer.eq(''),r.mark.eq('p'),r.mark.eq('?'),
                             r.arm.ne(r.expected),r.answer.eq(r.mark.map(LABELS))],
                            ['missing','withheld','on parked','on unclear','wrong arm','agree'],'opposite')
    return r.drop(columns='match')


def numbers(t):
    q = t[t.mark.isin(LABELS)]
    n = dict(clear=len(q),**q.result.value_counts().reindex(RESULTS,fill_value=0).to_dict())
    n.update(unclear=t.mark.eq('?').sum(),on_unclear=t.result.eq('on unclear').sum(),
             parked=t.mark.eq('p').sum(),on_parked=t.result.eq('on parked').sum())
    return n


def draw(q):
    palette = {'agree':TURNS['through'],'missing':(86,93,255),'withheld':GOLD,
               'on unclear':(225,130,248),'on parked':(86,93,255)}
    for f,g in q.groupby('source_frame'):
        raw = cv2.imread(str(extra/f'raw-{f}.png'))
        for r in g.itertuples():
            c = palette.get(r.result,(70,70,250))
            if r.mark in ('p','?') and r.result not in ('on unclear','on parked'):
                c = LIGHT
            for color,size in [(BG,4),(c,2)]:
                cv2.circle(raw,(r.sheet_x,r.sheet_y),12,color,size,16)
        card = cv2.copyMakeBorder(raw,0,44,0,0,cv2.BORDER_CONSTANT,value=BG)
        labels = [text(14,534,f'Frame {f}',17,INK)]
        for j,s in enumerate(['agree','withheld','missing','unclear / parked','on unclear']):
            labels.append(text(166+145*j,534,s,16,palette.get(s,LIGHT)))
        titles(card,labels)
        save(extra/f'scored-{f}.jpg',card)


def load(clip):
    k = pd.read_csv(extra/f'input-{clip}.csv')
    k = k[~k.class_name.isin(['person','bicycle'])].copy().reset_index(drop=True)
    for col in ['link','where','basis']:
        k[col] = k[col].fillna('')
    return k


def main():
    m = pd.read_csv(MARKS).rename(columns={'frame':'source_frame'})
    m['x'],m['y'] = m.sheet_x-48+1370,m.sheet_y-32-100
    m['expected'] = m.sector.replace({'A':A})
    m['pick'] = m.index+1
    trials = []
    for clip,seq in schedule().items():
        k = load(clip)
        h = m[m.source_frame.isin(seq)]
        if set(h.source_frame)!=set(seq[5::10]):
            raise ValueError('Missing frame')
        for mode in ['primary point','primary stable',*MODELS]:
            t = answers(k,mode)
            for tol in [TOL,TOL*.75,TOL*.5]:
                trials.append(checks(h,t,mode,tol).assign(clip=clip))
            if mode=='consensus':
                t.to_csv(extra/f'positions-{clip}.csv',index=False)
    all_picks = pd.concat(trials,ignore_index=True)
    all_picks.to_csv(extra/'picks.csv',index=False,float_format='%.5f')
    rows = []
    for (clip,method,tol),v in all_picks.groupby(['clip','method','tolerance']):
        for arm,q in [('all',v),*v.groupby('sector')]:
            rows.append(dict(clip=clip,method=method,tolerance=tol,arm=arm,**numbers(q)))
    scores = pd.DataFrame(rows)
    scores.to_csv(extra/'scores.csv',index=False)
    view = scores[scores.arm.eq('all')&scores.tolerance.eq(TOL)]
    print(view.drop(columns=['tolerance','arm']).to_string(index=False))
    chosen = all_picks[all_picks.method.eq('consensus')&all_picks.tolerance.eq(TOL)]
    draw(chosen)
    print('Results by arm',chosen[chosen.mark.isin(LABELS)].groupby(['sector','result']).size())


def opening_transfer():
    from junction_evidence import boxes_windows as windows
    from junction_video import turn_name
    table = pd.read_csv(dest/'additional.csv')
    rows = []
    for root,clip,seq in windows():
        periods = [j for j,(a,b) in enumerate(WINDOWS) if a<seq[-1]/FPS and b>seq[0]/FPS]
        if len(periods)>1:
            raise ValueError('Clip overlaps multiple survey periods')
        omit = periods[0] if periods else None
        ref = layout()[A] if omit is None else without_window(omit)
        k = pd.read_csv(root/f'input-{clip}.csv')
        k = k[~k.class_name.isin(['person','bicycle'])]
        eligible = table[table['clip'].eq(clip)&(table.origin.eq(A)|table.destination.eq(A))]
        views = {m:cross_sections(k,m,omit_window=omit) for m in MODELS}
        for e in eligible.itertuples():
            end,gate,step = ('in',e.entry_frame,-stride) if e.origin==A else ('out',e.exit_frame,stride)
            frames = range(gate,gate+4*step,step)
            row = dict(clip=clip,track_id=e.track_id,piece=e.piece,source_frame=gate,
                       turn=turn_name(e.origin,e.destination),end=end,
                       omitted=omit if omit is not None else -1,
                       flow_mid=(ref['near']+ref['rim'])/2,
                       texture_mid=sum(ref['surfaces'][0][:2])/2)
            for method,q in views.items():
                seen = q[q.piece.eq(e.piece)&q.gate.eq(A)&q.source_frame.isin(frames)]
                if method=='consensus' and len(seen)!=4:
                    raise ValueError('Missing gate observation')
                votes = qualified(seen,stride)
                if not votes.empty and (len(votes)!=1 or votes.end.item()!=end):
                    raise ValueError('Inconsistent opening direction')
                row[method] = votes.label.item() if len(votes) else ''
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(dest/'opening-transfer.csv',index=False,float_format='%.6f')
    print(t.assign(**{m:t[m].ne('') for m in MODELS}).groupby('turn').agg(
        n=('clip','size'),motion=('motion','sum'),texture=('texture','sum'),both=('consensus','sum')))
    print(t.groupby(['turn','end','consensus']).size().to_string())


def run_junction_checks():
    import sys
    opening_transfer() if '--opening' in sys.argv else main()


# --- junction_routes ---
# Does the shape inside the intersection support the gate pair? No endpoint imputation.


MARGIN = 2*PPM
MAX_COST = .5*width_prior()


@dataclass
class Passage:
    clip: str
    piece: int
    track: int
    origin: str
    destination: str
    path: pd.DataFrame

    @property
    def line(self):
        return self.path[['x','y']].values

    @property
    def name(self):
        return self.origin+' > '+self.destination


def observed(k,stride,clip,piece,start,stop,a,b):
    g = k[k.piece.eq(piece)&k.source_frame.between(start,stop)]
    if (len(g)<2 or g.source_frame.iloc[0]!=start or g.source_frame.iloc[-1]!=stop
            or not g.source_frame.diff().dropna().eq(stride).all() or g.track_id.nunique()!=1):
        raise ValueError('Discontinuous track')
    return Passage(str(clip),int(piece),int(g.track_id.iloc[0]),a,b,g)


def original_lines():
    k,stride,events = original()
    return [observed(k,stride,'main',e.piece,e.entry_frame,e.exit_frame,e.origin,e.destination)
            for e in events.itertuples()]


def new_lines(folder=None,alternate=None):
    # Do not select for clear side, image class, or agreement with a prototype.
    # Qualify a visit by measured movement within the broad portal alone.
    clips = {stress:challenge,returns:turns}.get(folder,schedule())
    for clip,seq in clips.items():
        if alternate is None and folder is None:
            k = load(clip)
        else:
            source = folder if alternate is None else alternate
            k = pd.read_csv(source/f'input-{clip}.csv')
            k = k[~k.class_name.isin(['person','bicycle'])]
        if folder is not None:
            index, = [i for i,(a,b) in enumerate(WINDOWS) if seq[0]/FPS<b and seq[-1]/FPS>a]
            q = cross_sections(k,'motion',omit_window=index)
        else:
            q = cross_sections(k)
        yield from passages(k,q,clip)


def passages(k,q,clip):
    s = qualified(q.assign(lateral='inside'),stride)
    for piece,g in s.groupby('piece'):
        groups = [p for _,p in g.groupby(
            (g.link.ne(g.link.shift())|g.end.ne(g.end.shift())|
             g['first'].sub(g['last'].shift()).gt(stride)).cumsum())]
        for a,b in zip(groups,groups[1:]):
            u,v = a.iloc[-1],b.iloc[0]
            if u.end!='in' or v.end!='out' or u.link==v.link or u['last']>=v['first']:
                continue
            yield observed(k,stride,clip,piece,u['last'],v['first'],u.link,v.link)


def controls():
    k,stride,_ = original()
    table = pd.read_csv(out/'movements.csv')
    for e in table[table.model.eq('road')&~table.counted].itertuples():
        g = k[k.path_id.eq(e.path_id)&k.source_frame.between(e.entry_frame,e.exit_frame)]
        broken = g.piece.nunique()!=1 or g.source_frame.diff().dropna().ne(stride).any()
        if broken:
            yield dict(track_id=e.track_id,reason='gap',query=False)
            continue
        z = observed(k,stride,'control',g.piece.iloc[0],e.entry_frame,e.exit_frame,e.origin,e.destination)
        yield dict(track_id=e.track_id,reason='unsupported gate',query=True,line=z)


def prototypes(items,omit=None):
    # Exclude the entire track from the calibration gallery for this trial.
    categories = {}
    for z in items:
        if (z.clip,z.track)!=omit:
            categories.setdefault(z.name,[]).append(z)
    return {key:members[medoid([z.line for z in members])] for key,members in categories.items()}


def samples(line,n=41):
    s = distance(line)
    return along(line,np.linspace(0,s[-1],n))


def oriented(line,n=41):
    """Positions plus local direction, probed at half an approach width.

    The 4D distance is the RMS positional error of two points, one half-width
    forward and one half-width back along each tangent. No velocity estimates.
    """
    end = distance(line)[-1]
    stations = np.linspace(0,end,n)
    p = along(line,stations)
    before = along(line,np.maximum(stations-MAX_COST,0.))
    after = along(line,np.minimum(stations+MAX_COST,end))
    d = after-before
    span = np.linalg.norm(d,axis=1,keepdims=True)
    if (span<=0).any():
        raise ValueError('Direction undefined')
    return np.column_stack([p,d*(MAX_COST/span)])


def ordered_cost(q,ref):
    """Minimum mean distance to a monotonically ordered part of a reference.
    Free start and end, so no hint about the phase of a masked test path.
    """
    dist = np.linalg.norm(q[:,None]-ref[None,:],axis=2)
    acc = dist[0]
    for row in dist[1:]:
        acc = row+np.minimum.accumulate(acc)
    return float(acc.min()/len(q))


def rank(query,library):
    # Only the (x,y) sequence enters here. Never use entry/exit IDs, time or speed.
    costs = {arm:min(ordered_cost(query,z) for z in lines) for arm,lines in library.items()}
    winner,other = sorted(costs,key=costs.get)[:2]
    d = costs[winner]
    gap = costs[other]-d
    return dict(nearest=winner,next_best=other,mean_px=d,margin_px=gap,
                resolved=d<=MAX_COST and gap>MARGIN)


def evaluate(queries,train):
    for item in queries:
        skip = (item.clip,item.track)
        centroids = prototypes(train,skip)
        libraries = {'chord':{},'medoid':{},'exemplars':{},'direction':{}}
        for name,representative in centroids.items():
            libraries['chord'][name] = [samples(representative.line[[0,-1]],161)]
            libraries['medoid'][name] = [samples(representative.line,161)]
            libraries['direction'][name] = [oriented(representative.line,161)]
            libraries['exemplars'][name] = [samples(z.line,161) for z in train
                                             if (z.clip,z.track)!=skip and z.name==name]
        for cut in [0,.2,.35]:
            # Remove actual endpoint observations *before* resampling. No chord
            # drawn through a clipped endpoint can expose its true position.
            stations = distance(item.line)
            rel = stations/stations[-1]
            visible = item.line[(rel>=cut)&(rel<=1-cut)]
            if len(visible)<2:
                raise ValueError('Fragment too short to compare')
            for mode,lib in libraries.items():
                query = oriented(visible) if mode=='direction' else samples(visible)
                result = rank(query,lib)
                yield dict(clip=item.clip,track_id=item.track,piece=item.piece,
                           first=item.path.source_frame.iloc[0],last=item.path.source_frame.iloc[-1],
                           method=mode,cut=cut,seen=len(visible),total=len(item.path),
                           expected=item.name,correct=item.name==result['nearest'],
                           exemplar=centroids[result['nearest']].track if mode!='exemplars' else None,
                           **result)


def stats(table):
    rows = []
    for (source,mode,cut),q in table.groupby(['set','method','cut']):
        rows.append(dict(sample=source,method=mode,trim=cut,queries=len(q),
                         nearest_agrees=q.correct.sum(),confident=q.resolved.sum(),
                         resolved_agrees=(q.resolved&q.correct).sum(),
                         conflicting=(q.resolved&~q.correct).sum(),
                         median_px=q.mean_px.median(),p90_px=q.mean_px.quantile(.90)))
    return pd.DataFrame(rows)


def routes_main():
    train = original_lines()
    test = list(new_lines())
    negative = []
    controls_to_score = []
    for row in controls():
        if row['query']:
            controls_to_score.append(row.pop('line'))
        negative.append(row)
    df = pd.DataFrame(evaluate(train+test+controls_to_score,train))
    df['set'] = df['clip'].where(df['clip'].isin(['main','control']),'transfer')
    df['exemplar'] = df.exemplar.astype('Int64')
    df.to_csv(dest/'shapes.csv',index=False,float_format='%.5f')
    pd.DataFrame(negative).to_csv(dest/'excluded.csv',index=False)
    report = stats(df)
    report.to_csv(dest/'routes.csv',index=False,float_format='%.4f')
    print(report[report['sample']!='control'].round(2).to_string(index=False))
    print('Negative',df[df['set'].eq('control')&df.method.eq('medoid')].iloc[0][
        ['expected','nearest','mean_px','margin_px','resolved']].to_dict())


def stress_test():
    test = list(new_lines(stress))
    df = pd.DataFrame(evaluate(test,original_lines()))
    df['set'] = 'outbound'
    df['exemplar'] = df.exemplar.astype('Int64')
    df.to_csv(stress/'shapes.csv',index=False,float_format='%.5f')
    report = stats(df)
    report.to_csv(stress/'routes.csv',index=False,float_format='%.4f')
    print(report.round(2).to_string(index=False))
    print(df[df.method.eq('direction')&df.cut.eq(0)].groupby(['expected','correct','resolved']).size())


def run_junction_routes():
    import sys
    stress_test() if '--stress' in sys.argv else routes_main()


# --- junction_novel ---
# Test same-arm returns as a new movement. Do not retrain from the test cars.


def survey():
    r = layout()['NW-E']
    x,y,w = r['hi'],r['near'],r['width']
    frames = [f for f in FIND if f/FPS<30 or 69<f/FPS<91]
    cards = []
    for f,im in observations(frames):
        h = im[round(y-w):round(y-w)+230,round(x-w):round(x-w)+420].copy()
        h = cv2.copyMakeBorder(h,26,0,0,0,cv2.BORDER_CONSTANT,value=BG)
        titles(h,[text(8,12,str(round(f/FPS)),16,INK)])
        cards.append(h)
    while len(cards)%4:
        cards.append(np.zeros_like(cards[0]))
    grid = np.vstack([np.hstack(cards[j:j+4]) for j in range(0,len(cards),4)])
    save(dest/'reversal-survey.jpg',cv2.resize(grid,None,fx=.73,fy=.73,interpolation=cv2.INTER_AREA))


def arm(key):
    return 'A' if key=='south' else key.split('-')[0]


def return_evidence(z):
    if arm(z.origin)!=arm(z.destination) or z.origin==z.destination:
        return None
    # The calibrated link ends before the physical curb ends. This checks the
    # excursion beyond the mapped section, not clearance from an obstacle.
    a,b = layout()[z.origin],layout()[z.destination]
    x,y = z.line.T
    s = x*a['sign']
    two = [p[:,0]*a['sign'] for label,p,_ in links() if label in (z.origin,z.destination)]
    mapped_end = max(t.max() for t in two)
    peak = int(np.argmax(s))
    reaches = (s[peak]-mapped_end)/a['width']
    good = (0<peak<len(s)-1 and reaches>.5 and s[peak]-max(s[0],s[-1])>.5*a['width']
            and abs(y[-1]-y[0])>.5*a['width']
            and (y[0]-a['near'])*(y[-1]-b['near'])<0)
    return dict(past_link_widths=float(reaches),peak_frame=int(z.path.source_frame.iloc[peak]),
                passes_return_test=bool(good),span_px=float(abs(y[-1]-y[0])))


def compare(z,train):
    # Use identical shape, scale, trimming and rejection for both galleries.
    library = prototypes(train,(z.clip,z.track))
    bank = {name:[oriented(p.line,161)] for name,p in library.items()}
    stations = distance(z.line)
    rel = stations/stations[-1]
    for cut in (0,.2,.35):
        visible = z.line[(rel>=cut)&(rel<=1-cut)]
        if len(visible)<2:
            yield dict(cut=cut,seen=len(visible),nearest='',correct=False,resolved=False)
            continue
        r = rank(oriented(visible),bank)
        yield dict(cut=cut,seen=len(visible),correct=r['nearest']==z.name,**r)


def novel_evaluate():
    existing = original_lines()
    test = list(new_lines())
    pressure = list(new_lines(stress))
    final = list(new_lines(returns))
    old_controls = [c['line'] for c in controls() if c['query']]
    novel = [z for z in pressure if (m:=return_evidence(z)) and m['passes_return_test']]
    if len(novel)<2:
        raise ValueError('No replicated new route')
    records,points,attempts,layer = [],[],[],[]
    marked = pd.read_csv(Path(__file__).with_name('junction_traversals.csv'))
    for label,passages in [('main',existing),('transfer',test),('outbound',pressure),
                           ('returns',final),('unsupported',old_controls)]:
        for z in passages:
            check = return_evidence(z)
            a,b = z.path.source_frame.iloc[[0,-1]].astype(int)
            key = dict(sample=label,clip=z.clip,track_id=z.track,piece=z.piece,expected=z.name)
            for size,train in [('six',existing),('extended',existing+novel)]:
                for trial in compare(z,train):
                    attempts.append(dict(**key,library=size,**trial))
            if label in ('main','unsupported'):
                continue
            status = 'not marked'
            pick = marked[marked['clip'].eq(int(z.clip))&marked.track_id.eq(z.track)]
            if not pick.empty:
                pair = (pick.from_arm.item(),pick.to_arm.item())
                status = 'consistent' if pair==(arm(z.origin),arm(z.destination)) else 'disagrees'
            row = dict(**key,origin=z.origin,destination=z.destination,entry_frame=a,exit_frame=b,
                       sampled_images=status,same_arm=bool(check))
            if check:
                row.update(check)
            records.append(row)
            layer.append(line(z.path,'supplemental passage',**row))
            p = z.path[['source_frame','track_id','piece','x','y']].copy()
            p['clip'],p['expected'],p['sample'] = z.clip,z.name,label
            points.append(p)
    table = pd.DataFrame(records)
    table['peak_frame'] = table.peak_frame.astype('Int64')
    table.to_csv(dest/'additional.csv',index=False,float_format='%.5f')
    pd.concat(points).to_csv(dest/'additional-samples.csv',index=False,float_format='%.7f')
    old = json.loads((out/'network.geojson').read_text())
    data = dict(type='FeatureCollection',calibration=cal,attribution=old['attribution'],
                name='Separate video checks',features=layer)
    (dest/'additional.geojson').write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    q = pd.DataFrame(attempts)
    q.to_csv(dest/'extension-test.csv',index=False,float_format='%.6f')
    q['mistake'] = q.resolved&~q.correct
    print(table[table.same_arm].round(2).to_string(index=False))
    print(q[q.cut.eq(.2)].groupby(['sample','library']).agg(
        n=('piece','size'),first=('correct','sum'),resolved=('resolved','sum'),
        errors=('mistake','sum')).to_string())
    print(q[q.expected.eq(novel[0].name)&q.cut.eq(.2)][
        ['clip','track_id','library','nearest','resolved','mean_px','margin_px']].round(1).to_string(index=False))


def run_junction_novel():
    survey()
    novel_evaluate()


# --- junction_compare ---
# Check rerun passages by time and geometry. Never assume IDs survive reassociation.


compare_windows = boxes_windows


def prepare():
    changed = pd.read_csv(trial/'tracks.csv')
    for folder,clip,seq in compare_windows():
        orig = pd.read_csv(folder/f'input-{clip}.csv')
        riders = orig[orig.track_id.ge(10000)]
        source = changed[(changed['clip']==clip)&changed.class_name.ne('motorcycle')]
        if source.track_id.max()>=10000:
            raise ValueError('ID collision')
        z = project(source,alignment(folder)).drop(columns='link')
        t = pd.concat([z,riders[z.columns]]).sort_values(['track_id','source_frame']).reset_index(drop=True)
        t['piece'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
        if t.duplicated(['track_id','source_frame']).any() or set(t.source_frame)!=set(seq):
            raise ValueError('Invalid replay')
        t.to_csv(trial/f'input-{clip}.csv',index=False)


def pair(p,q):
    if p.clip!=q.clip:
        return None
    shared,i,j = np.intersect1d(p.path.source_frame,q.path.source_frame,return_indices=True)
    if len(shared)<.8*max(len(p.path),len(q.path)):
        return None
    err = np.linalg.norm(p.line[i]-q.line[j],axis=1)
    if np.median(err)>8:
        return None
    return dict(common=len(shared),median=float(np.median(err)),maximum=float(np.max(err)))


def matches(old,new):
    seen = set()
    for p in old:
        choices = [(i,m) for i,q in enumerate(new) if (m:=pair(p,q)) is not None]
        if not choices:
            yield p,None,'lost',{}
            continue
        if len(choices)>1 or choices[0][0] in seen:
            raise ValueError('Ambiguous match: check raw images')
        i,m = choices[0]
        seen.add(i)
        q = new[i]
        exact = m['maximum']<1e-5 and m['common']==len(p.line)==len(q.line) and p.name==q.name
        yield p,q,('same' if exact else 'changed'),m
    for i,q in enumerate(new):
        if i not in seen:
            yield None,q,'new',{}


def table():
    # Same periods, gallery and selection as the raw control. Matched passages
    # never enter the novelty gallery, even if the track numbers have changed.
    old,new = [],[]
    for folder in [None,stress,returns]:
        old.extend(new_lines(folder))
        new.extend(new_lines(folder,alternate=trial))
    bank = original_lines()
    extended = bank+[z for z in new_lines(stress) if (return_evidence(z) or {}).get('passes_return_test')]
    rows,probes,features = [],[],[]
    for p,q,status,m in matches(old,new):
        clip = int((p or q).clip)
        row = dict(clip=clip,status=status,old_id=p.track if p else None,new_id=q.track if q else None,
                   old_arm_pair=p.name if p else None,new_arm_pair=q.name if q else None,**m)
        if status=='new' or status=='changed':
            key = dict(clip=clip,track_id=q.track,piece=q.piece,expected=q.name,
                       entry_frame=int(q.path.source_frame.iloc[0]),exit_frame=int(q.path.source_frame.iloc[-1]))
            check = return_evidence(q) or {}
            for mode,library in [('six',bank),('extended',extended)]:
                for result in compare(q,library):
                    probes.append(dict(**key,library=mode,**result))
            features.append(line(q.path,'alternative passage',**key,**check))
            row.update(key,**check)
        rows.append(row)
    r = pd.DataFrame(rows)
    for column in ('old_id','new_id','track_id','piece','entry_frame','exit_frame','peak_frame','common'):
        if column in r:
            r[column] = r[column].astype('Int64')
    r.to_csv(trial/'crossings.csv',index=False,float_format='%.8f')
    z = pd.DataFrame(probes)
    z.to_csv(trial/'tested.csv',index=False,float_format='%.5f')
    old_map = json.loads((out/'network.geojson').read_text())
    layer = dict(type='FeatureCollection',calibration=cal,attribution=old_map['attribution'],
                 name='Alternative input only',features=features)
    (trial/'changes.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))
    print(pd.crosstab(r['clip'],r.status).to_string())
    print(r[r.status!='same'].round(3).to_string(index=False))
    if len(z):
        print(z[z.cut.eq(.2)][['library','track_id','nearest','mean_px','margin_px','resolved']].round(1).to_string(index=False))


def run_junction_compare():
    prepare()
    table()


# --- junction_holes ---
# Two-ended image and detector checks for gaps, never a rewrite of the track table.


here = dest/'gap-check'
other = here/'separate'
LIMIT = 8


def family(c):
    return 'four' if c in ('car','van','bus','truck') else c


def dataset(folder):
    if folder==here:
        return original()[0],stabilization()
    from junction_evidence import boxes_windows as windows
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
        from junction_evidence import new_lines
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


def run_junction_holes():
    cv2.setNumThreads(2)
    folder = other if '--extra' in sys.argv else here
    if '--inspect' in sys.argv:
        inspect(folder)
    if '--detect' in sys.argv:
        detect(folder)
    if '--score' in sys.argv:
        score(folder)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "junction_transfer": run_junction_transfer,
        "junction_boxes": run_junction_boxes,
        "junction_checks": run_junction_checks,
        "junction_routes": run_junction_routes,
        "junction_novel": run_junction_novel,
        "junction_compare": run_junction_compare,
        "junction_holes": run_junction_holes,
    })
