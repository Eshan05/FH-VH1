"""Junction geometry. See README.md for study names."""

from approach_views import base, out, S, T, images, matrices, stabilization, np, pd, cv2, PPM, FPS, save, FIND, WINDOWS, transform, links, register, en, TO_EN, cal
from road_base import titles, text, INK, LIGHT, BG
from approach_routes import load, DWELL, width_prior, continue_flow, displacement
import json
from functools import lru_cache
from approach_rules import faces, EDGE, BAND_GUARD
from road_studies import feature
from road_metrics import distance

# --- junction_views ---
# Rectify the junction outside the carriageway-only strips, with unchanged optics.


dest = base.parent / 'junction-flow'
# Pixel crop in the common rectified view; no classification depends on this crop.
box = (1230, -480, 2430, 580)


def crop(bounds):
    left, top, right, bottom = bounds
    return np.array([[1.,0.,-left],[0.,1.,-top],[0.,0.,1.]]), (right-left,bottom-top)


def plane(raw, mat, bounds=box):
    offset, shape = crop(bounds)
    return cv2.warpPerspective(raw, offset @ S @ T @ mat, shape)


def ticks(im, bounds=box):
    x, y, r, b = bounds
    buf = cv2.copyMakeBorder(im, 32, 0, 48, 0, cv2.BORDER_CONSTANT, value=BG)
    labels = []
    for u in range(50*(x//50+1),r-15,50):
        labels.append(text(48+u-x,14,str(u),14,LIGHT,'mm'))
        cv2.line(buf,(48+u-x,25),(48+u-x,31),INK,1)
    for v in range(50*(y//50+1),b-10,50):
        labels.append(text(20,32+v-y,str(v),14,LIGHT,'mm'))
        cv2.line(buf,(41,32+v-y),(47,32+v-y),INK,1)
    titles(buf,labels)
    return buf


def inspect():
    dest.mkdir(parents=True,exist_ok=True)
    mats = stabilization()
    for f, raw in images([9950,10262,10400,10610]):
        save(dest/f'view-{f}.jpg', ticks(plane(raw,mats[f])))


def surface():
    dest.mkdir(parents=True,exist_ok=True)
    mats = matrices()
    medians = []
    for start, stop in WINDOWS:
        group = [f for f in FIND if start - .1 <= f/FPS < stop]
        samples = [cv2.cvtColor(plane(raw,mats[f]), cv2.COLOR_BGR2GRAY)
                   for f, raw in images(group)]
        values = np.stack(samples)
        half = len(samples)//2
        values.partition(half,axis=0)
        medians.append(values[half].copy())
        save(dest/f'window-{start}.png',medians[-1])
        print(start,len(samples))
    gray = np.median(medians,axis=0).astype(np.uint8)
    save(dest/'surface.png',gray)
    save(dest/'indexed.jpg',ticks(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)))


def run_junction_views():
    import sys
    cv2.setNumThreads(2)
    if '--survey' in sys.argv:
        surface()
    else:
        inspect()


# --- junction_paths ---
# Keep approach evidence and physical continuity distinct. Never span missing observations.


# Label time is the nearest supported observation, not the time the track crossed a gate.
def original():
    k,stride = load()
    e = pd.read_csv(base/'gate-context.csv')
    fixed = pd.read_csv(out/'movements.csv')
    truth = fixed[fixed.model.eq('road') & fixed.counted]
    keys = ['track_id','path_id','origin','destination','entry_frame','exit_frame','movement']
    pd.testing.assert_frame_equal(e[keys],truth[keys].reset_index(drop=True))
    return k,stride,e


def legs(k, e, stride):
    """Walk away from a gate only as far as the same uninterrupted arm permits."""
    for event in e.itertuples():
        part = k[k.piece.eq(event.piece)]
        core = part[part.source_frame.between(event.entry_frame,event.exit_frame)]
        expected = np.arange(event.entry_frame,event.exit_frame+1,stride)
        if (not np.array_equal(core.source_frame.to_numpy(),expected)
                or not part.track_id.eq(event.track_id).all() or not part.path_id.eq(event.path_id).all()):
            raise ValueError('Missing samples or changed identity')
        for end,stamp,arm in [('in',event.entry_frame,event.origin),('out',event.exit_frame,event.destination)]:
            q = part[part.source_frame.le(stamp) if end=='in' else part.source_frame.ge(stamp)]
            q = q.sort_values('source_frame',ascending=end=='out')
            broken = q.link.ne(arm) | q.travel.ne(end) | q.source_frame.diff().abs().fillna(stride).ne(stride)
            q = q[broken.cumsum().eq(0)]
            if q.empty or q.source_frame.iloc[0]!=stamp:
                raise ValueError('Wrong gate')
            yield event,end,stamp,arm,q


def best(q,stride,side,group,seconds=DWELL):
    # Rows are in increasing distance in time from this gate, even inbound.
    n = 1 + int(np.ceil(seconds*FPS/stride))
    for _,p in q.groupby((q[side].ne(q[side].shift()) | q[group].ne(q[group].shift())
                          | q.source_frame.diff().abs().ne(stride)).cumsum()):
        if p[side].iloc[0] and len(p)>=n:
            return p.iloc[:n]


def summarize(df,method):
    pairs = df.pivot(index=['piece','entry_frame'],columns='end',values='age_s')
    t = pairs.notna()
    return dict(method=method,events=len(pairs),inbound=t['in'].sum(),outbound=t.out.sum(),
                both=t.all(axis=1).sum(),neither=(~t).all(axis=1).sum(),
                at_gates=pairs.eq(0).all(axis=1).sum(),recent=pairs.le(1).all(axis=1).sum())


def audit():
    k,stride,e = original()
    fringe = pd.read_csv(base/'fringe.csv')
    idx = ['track_id','source_frame','piece','link']
    k['edge'] = np.where(pd.MultiIndex.from_frame(k[idx]).isin(pd.MultiIndex.from_frame(fringe[idx])),
                         'outer','')
    k['fringe_part'] = k.map_part
    records = []
    for ev,end,f,arm,g in legs(k,e,stride):
        for name,span in [('primary',DWELL),('one sample',0),('with prior fringe',DWELL)]:
            p = best(g,stride,'where','map_part',span)
            basis = 'primary'
            if name=='with prior fringe' and p is None:
                p = best(g,stride,'edge','fringe_part')
                basis = 'fringe'
            stamp = None if p is None else int(p.source_frame.iloc[0])
            age = (abs(stamp-f)/FPS) if stamp is not None else None
            label = '' if p is None else p['where' if basis=='primary' else 'edge'].iloc[0]
            if name=='primary':
                prev = getattr(ev,end+'_label')
                prev_stamp = getattr(ev,end+'_stamp')
                if (label!=(prev if pd.notna(prev) else '') or
                        stamp!=(int(prev_stamp) if pd.notna(prev_stamp) else None)):
                    raise ValueError('Prior approach evidence did not reproduce')
            records.append(dict(method=name,piece=ev.piece,track_id=ev.track_id,path_id=ev.path_id,
                                entry_frame=ev.entry_frame,end=end,link=arm,gate=f,
                                samples=len(g),source_labels=g['where'].ne('').sum(),
                                source_basis=getattr(ev,end+'_basis'),
                                reason=g.reason.value_counts().index[0],label=label,
                                stamp=stamp,age_s=age))
    d = pd.DataFrame(records)
    d['stamp'] = d.stamp.astype('Int64')
    d.to_csv(dest/'audit.csv',index=False,float_format='%.5f')
    results = pd.DataFrame([summarize(g,n) for n,g in d.groupby('method',sort=False)])
    results.to_csv(dest/'controls.csv',index=False)
    print(results.to_string(index=False))
    gaps = d[d.method.eq('primary')&d.label.eq('')]
    print(gaps.groupby(['link','reason']).size())


def run_junction_paths():
    audit()


# --- junction_motion ---
# Independent motion across a side-road mouth and interval checks on raw images.


# We use the same opening in both directions. No lane, origin or destination
# labels from the replay enter the location of the split.
def mouth():
    arms = list(links())
    joins = [a[np.argmax(a[:,0]) if l.startswith('NW-') else np.argmin(a[:,0])]
             for l,a,_ in arms]
    centre = np.mean(joins,axis=0)
    data = json.loads((out/'network.geojson').read_text())
    ends = []
    for f in data['features']:
        if f['properties']['role']!='side approach':
            continue
        xy = transform(S,en(f['geometry']['coordinates']))
        ends.append(xy[np.argmin(abs(xy[:,1]-centre[1]))])
    if len(ends)!=2 or np.ptp(np.array(ends)[:,1])>width_prior()/3:
        raise ValueError('No paired mouth in this map')
    x,y = np.mean(ends,axis=0)
    if y>=centre[1]:
        raise ValueError('Unexpected strip orientation')
    return x,y,float(width_prior())


def flow_points(a,x,y,rx,ry):
    x,y = int(round(x)),int(round(y))
    if x<rx or y<ry or x+rx>=a.shape[1] or y+ry>=a.shape[0]:
        return np.empty((0,1,2),'float32')
    p = cv2.goodFeaturesToTrack(a[y-ry:y+ry+1,x-rx:x+rx+1], maxCorners=48,
                                qualityLevel=.01,minDistance=2,blockSize=3)
    if p is None:
        return np.empty((0,1,2),'float32')
    return p+np.float32([x-rx,y-ry])


def gray(raw,mat,bounds):
    return cv2.cvtColor(plane(raw,mat,bounds),cv2.COLOR_BGR2GRAY)


def mouth_motion():
    x,y,w = mouth()
    area = tuple(round(v) for v in (x-2.5*w,y-1.4*w,x+2.5*w,y+w))
    occ = pd.read_csv(base/'occupancy.csv')
    occ = occ[occ.x.between(x-1.7*w,x+1.7*w)&occ.y.between(y-.5*w,y+.05*w)]
    m = matrices()
    result = []
    # Existing detections came from rectified strips at f; only the target
    # image at f+3 is new. The original strip did not contain any negative y.
    ref = sorted(occ.source_frame.unique())
    frames = {f:i for i,g in enumerate(WINDOWS) for f in FIND if g[0]-.1<=f/FPS<g[1]}
    pairs = {f+3:f for f in ref}
    for t,img,mat,n,err in register(set(ref)|set(pairs)):
        if t in m:
            a = gray(img,m[t],area)
            prev = t
            continue
        f = pairs[t]
        if f!=prev:
            raise ValueError('Pair not aligned')
        b = gray(img,mat,area)
        for r in occ[occ.source_frame.eq(f)].itertuples():
            rx,ry = (max(5,round(.35*s)) for s in (r.length,r.width))
            p = flow_points(a,r.x-area[0],r.y-area[1],rx,ry)
            q,keep = continue_flow(a,b,p)
            dx,dy,support = displacement(p,q,keep)
            result.append([f,frames[f],n,err,r.kind,r.confidence,r.x,r.y,dx,dy,support])
        if len(result)%30<3:
            print('Motion samples',len(result),f,flush=True)
    names = 'source_frame window inliers residual_px kind confidence x y dx dy support'.split()
    df = pd.DataFrame(result,columns=names)
    if set(df.source_frame)!=set(ref) or len(df)!=len(occ):
        raise ValueError('Incomplete fit')
    df.to_csv(dest/'mouth-motion.csv',index=False,float_format='%.6f')


def run_junction_motion():
    cv2.setNumThreads(2)
    if (dest/'mouth-motion.csv').exists():
        raise FileExistsError('Motion run already available')
    mouth_motion()


# --- junction_gates ---
# A geometric gate is not a lane. Only the observed four-sample runs can vote.


A = 'south'
SIDE = ['NW half','SE half']
MODELS = ['motion','texture','consensus']


def flanks(gray):
    """Find the two sustained changes in pavement texture beside the mouth."""
    x,y,w = mouth()
    data = gray[round(y-.4*w)-box[1]:round(y)-box[1]].astype(float)
    if len(data)<2 or not np.all(data[:,round(x-2.5*w)-box[0]:round(x+2.5*w)-box[0]]>0):
        raise ValueError('Mouth outside visible survey')
    rough = np.log1p(sum(abs(g) for g in np.gradient(data))).mean(axis=0)
    cum = np.r_[0,np.cumsum(rough)]
    reach = round(.4*w)
    ends = []
    for sign in (-1,1):
        i = round(x)-box[0] + sign*np.arange(round(.7*w),round(2*w))
        score = sign*(cum[i+reach]+cum[i-reach]-2*cum[i])/reach
        j = np.argmax(score)
        ends.append((i[j]+box[0],score[j]))
    return dict(lo=ends[0][0],hi=ends[1][0],contrast=min(q[1] for q in ends))


def traffic():
    q = pd.read_csv(dest/'mouth-motion.csv')
    # A single portal: do not use direction to infer side, or count a parked body as flow.
    ok = ((q.confidence>=.4)&(q.dy.abs()>=1.5)&(q.dy.abs()>=.7*q.dx.abs())&
          (q.support>=4)&(q.residual_px<=1))
    return q[ok].copy()


def fit_mouth():
    z = traffic()
    if set(z.window)!=set(range(len(WINDOWS))) or z.groupby('window').size().min()<5:
        raise ValueError('Not enough independent windows for a crossing band')
    rows = []
    for i in [-1,*range(len(WINDOWS))]:
        d = z[z.window.ne(i)]
        lo,hi = np.quantile(d.x,[.05,.95])
        rows.append(dict(source='motion',omitted=i,window=-1,lo=lo,hi=hi,n=len(d)))
        key = 'surface' if i==-1 else f'window-{WINDOWS[i][0]}'
        row = flanks(cv2.imread(str(dest/f'{key}.png'),0))
        rows.append(dict(source='texture',omitted=-1,window=i,**row))
    df = pd.DataFrame(rows)
    df['mid'] = (df.lo+df.hi)/2
    if not (df['hi']>df.lo).all() or df.contrast.min()<=0:
        raise ValueError('Unresolved texture or crossing direction')
    df.to_csv(dest/'mouth.csv',index=False,float_format='%.6f')
    return df


@lru_cache(maxsize=1)
def layout():
    x,y,w = mouth()
    apertures = {}
    surfaces = list(faces())
    modes = pd.read_csv(base/'modes.csv').set_index('link')
    cap = pd.read_csv(base/'cap.csv')
    for name,a,b in links():
        sign = 1 if name.startswith('NW-') else -1
        i = np.argmax(sign*a[:,0])
        near,rim = a[i],b[i]
        # End faces are oblique. Cover the tip plus one normal approach width.
        edge = max(sign*near[0], sign*rim[0])
        start = min(sign*near[0], sign*rim[0])-w
        entries = [p.iloc[np.argmax(sign*p.x.to_numpy())] for key,_,p in surfaces if key==name]
        if not entries:
            continue
        ref = max(entries,key=lambda e:sign*e.x)
        if abs(ref.x*sign-edge)>w:
            continue
        # Second reference at the nearest measured approach section. Never
        # extrapolate paint or claim carriageway width between the two sections.
        near2 = ref.median_y
        compare = [(near2,ref.edge_y,.5),(near2,ref.unmasked_y,.5)]
        if modes.loc[name,'supported']:
            compare.append((near2,ref.edge_y,float(modes.loc[name,'split'])))
        p = cap[cap.link.eq(name)]
        if len(p):
            end = p.iloc[np.argmax(sign*p.x.to_numpy())]
            if abs(end.x*sign-edge)<=w:
                compare.append((end.near,end.rim,(end.split-end.near)/(end.rim-end.near)))
        apertures[name] = dict(axis=0,lo=start,hi=edge+EDGE*w,sign=sign,near=near[1],rim=rim[1],
                               width=w,ref_x=ref.x,compare=compare)
    b = pd.read_csv(dest/'mouth.csv')
    flow = b[b.source=='motion']
    pavement = b[b.source=='texture']
    first = flow[flow.omitted.eq(-1)].iloc[0]
    # The other five/six-window fits are checks, not extra observations.
    apertures[A] = dict(axis=1,lo=max(0.,y-.5*w),hi=y+EDGE*w,sign=1,near=first.lo,rim=first.hi,
                        width=w,ref_x=y,compare=[(q.lo,q.hi,.5) for q in flow.itertuples()],
                        surfaces=[(q.lo,q.hi,.5) for q in pavement.itertuples()])
    return apertures


def unresolved(r,guard=BAND_GUARD):
    """Outer bounds of all reference-dependent split bands, for both map and film."""
    refs = r['compare']+r.get('surfaces',[])+[(r['near'],r['rim'],.5)]
    lo = min(u+(v-u)*s-abs(u-v)*guard for u,v,s in refs)
    hi = max(u+(v-u)*s+abs(u-v)*guard for u,v,s in refs)
    return lo,hi


@lru_cache(maxsize=len(WINDOWS))
def without_window(i):
    """Recompute both references, not just flow, without the overlapping period."""
    if i not in range(len(WINDOWS)):
        raise ValueError('Unknown survey window')
    keep = [j for j in range(len(WINDOWS)) if j!=i]
    flow = traffic()
    flow = flow[flow.window.isin(keep)]
    bands = [(*np.quantile(flow.x[flow.window.ne(j)],[.05,.95]),.5) for j in [-1,*keep]]
    views = [cv2.imread(str(dest/f'window-{WINDOWS[j][0]}.png'),0) for j in keep]
    composite = np.median(np.stack(views),axis=0).astype('uint8')
    widths = [flanks(v) for v in [composite,*views]]
    if min(w['contrast'] for w in widths)<=0:
        raise ValueError('Missing independent pavement reference')
    return dict(layout()[A],near=bands[0][0],rim=bands[0][1],compare=bands,
                surfaces=[(w['lo'],w['hi'],.5) for w in widths])


def cross_sections(k,mode='consensus',guard=BAND_GUARD,*,omit_window=None):
    if mode not in MODELS:
        raise ValueError(mode)
    loc = k[['x','y']].to_numpy()
    result = []
    used = np.zeros(len(k),bool)
    if not k.index.is_unique:
        raise ValueError('Nonunique position index')
    for link,r in layout().items():
        if link==A and omit_window is not None:
            r = without_window(omit_window)
        axis = r['axis']
        s,t = loc[:,axis]*r['sign'],loc[:,1-axis]
        a,b = r['near'],r['rim']
        refs = r['compare']
        choices = SIDE if link==A else ['median','outer']
        if link==A:
            if mode=='texture':
                a,b,_ = r['surfaces'][0]
                refs = []
            if mode!='motion':
                refs = refs+r['surfaces']
        u = (t-a)/(b-a)
        # Keep the broad aperture guard separate from the paint and stream tests.
        # Adjacent main-road gates share a median: the near side is never expandable.
        lower = -EDGE if link==A else EDGE
        ok = (s>=r['lo'])&(s<=r['hi'])&(u>=lower)&(u<=1+EDGE)
        if np.any(used&ok):
            raise ValueError('Overlapping gates')
        used |= ok
        v = np.stack([u-.5,*[(t-l)/(h-l)-cut for l,h,cut in refs]])
        low,high = v.min(axis=0),v.max(axis=0)
        side = np.select([high < -guard,low > guard],choices,'')
        d = k[ok].copy()
        d['gate'],d['fraction'],d['along'],d['across'] = link,u[ok],s[ok],t[ok]
        d['low'],d['high'],d['lateral'] = low[ok],high[ok],side[ok]
        result.append(d)
    return pd.concat(result).sort_values(['piece','source_frame'])


def qualified(q,stride,seconds=DWELL):
    """Return windows within a single arm. Retain the labels on observed frames only."""
    size = max(2,1+int(np.ceil(seconds*FPS/stride)))
    keep = []
    # Rows on opposite sides of the guard never pool their support.
    changes = (q.piece.ne(q.piece.shift()) | q.source_frame.diff().ne(stride) |
               q.gate.ne(q.gate.shift()) | q.lateral.ne(q.lateral.shift()))
    for _,g in q.groupby(changes.cumsum()):
        arm = g.gate.iloc[0]
        if not g.lateral.iloc[0] or len(g)<size:
            continue
        xy = g[['along','across']].values
        for i in range(len(g)-size+1):
            m = xy[i:i+size]
            ds,dt = m[-1]-m[0]
            if abs(ds)<.10*layout()[arm]['width'] or abs(ds)<.7*abs(dt):
                continue
            if (np.diff(m[:,0])*np.sign(ds)<=0).any():
                continue
            way = 'in' if ds>0 else 'out'
            if arm!=A and (arm in ('NW-E','SE-W')) != (way=='in'):
                continue
            part = g.iloc[i:i+size]
            keep.append((g.piece.iloc[0], arm, way, g.lateral.iloc[0],
                         part.source_frame.iloc[0],part.source_frame.iloc[-1],
                         part.fraction.min(),part.fraction.max(),ds,dt))
    return pd.DataFrame(keep,columns='piece link end label first last low_u high_u ds dt'.split())


def context(k,stride,e,observations,candidates,seconds=DWELL):
    decisions = []
    for ev,end,gate,link,q in legs(k,e,stride):
        primary = best(q,stride,'where','map_part',seconds)
        in_leg = observations.loc[observations.index.intersection(q.index)]
        if len(in_leg) and (in_leg.gate!=link).any():
            raise ValueError('Cross-arm match')
        options = candidates[(candidates.piece==ev.piece)&(candidates.link==link)&
                             (candidates.end==end)&(candidates['first']>=q.source_frame.min())&
                             (candidates['last']<=q.source_frame.max())]
        row = dict(track_id=ev.track_id,piece=ev.piece,path_id=ev.path_id,
                   entry_frame=ev.entry_frame,exit_frame=ev.exit_frame,movement=ev.movement,
                   end=end,gate=gate,link=link,samples=len(q),
                   baseline_label=getattr(ev,end+'_label'),baseline_basis=getattr(ev,end+'_basis'),
                   baseline_age=getattr(ev,end+'_age_s'),aperture_label='',aperture_age=None,
                   label='',basis='',stamp=None,first=None,last=None,age_s=None)
        gate_q = in_leg[in_leg.source_frame.eq(gate)]
        row['gate_fraction'] = gate_q.fraction.iloc[0] if len(gate_q) else np.nan
        if len(gate_q):
            row['gate_low'],row['gate_high'] = gate_q.low.iloc[0],gate_q.high.iloc[0]
        if primary is not None:
            first,last = primary.source_frame.min(),primary.source_frame.max()
            p = primary.iloc[0]
            row.update(label=p['where'],basis=p.basis,first=first,last=last,stamp=p.source_frame,
                       age_s=abs(p.source_frame-gate)/FPS)
        if len(options):
            r = options.iloc[-1 if end=='in' else 0]
            f = r['last'] if end=='in' else r['first']
            age = abs(f-gate)/FPS
            row.update(aperture_label=r.label,aperture_age=age)
            # A local position can be newer than the nearest stable lane.
            # Preserve both; never overwrite paint in the per-frame layer.
            if primary is None or age<row['age_s']:
                row.update(label=r.label,basis='mouth' if link==A else 'approach side',
                           stamp=f,first=r['first'],last=r['last'],age_s=age)
        if row['label']:
            row['reason'] = 'stable'
        elif in_leg.empty:
            row['reason'] = 'outside aperture'
        elif not in_leg.lateral.ne('').any():
            row['reason'] = 'split uncertain'
        else:
            row['reason'] = 'short or inconsistent'
        decisions.append(row)
    d = pd.DataFrame(decisions)
    for col in ['stamp','first','last']:
        d[col] = d[col].astype('Int64')
    return d


def score():
    k,stride,e = original()
    controls = pd.read_csv(dest/'controls.csv')
    results,all_runs = [],[]
    for mode,guard,sec in [('motion',BAND_GUARD,DWELL),('texture',BAND_GUARD,DWELL),
                           ('consensus',BAND_GUARD,DWELL),('consensus',.10,DWELL),
                           ('consensus',.12,DWELL),('consensus',BAND_GUARD,.8),
                           ('consensus',BAND_GUARD,1.)]:
        obs = cross_sections(k,mode,guard)
        bouts = qualified(obs,stride,sec)
        d = context(k,stride,e,obs,bouts,sec)
        row = summarize(d,mode)
        row.update(dwell_s=sec,guard=guard)
        results.append(row)
        d['method'],d['guard'],d['dwell_s'] = mode,guard,sec
        all_runs.append(d)
        if (mode,guard,sec)==('consensus',BAND_GUARD,DWELL):
            d.to_csv(dest/'endpoints.csv',index=False,float_format='%.6f')
            q = obs[obs.piece.isin(e.piece)]
            fields = 'source_frame piece track_id gate x y fraction lateral along across low high where basis'.split()
            q[fields].to_csv(dest/'gate-samples.csv',index=False,float_format='%.7f')
            print(d.loc[d.label.eq(''),['track_id','end','link','reason','gate_fraction']].round(3).to_string(index=False))
    pd.concat(all_runs).to_csv(dest/'end-sensitivity.csv',index=False,float_format='%.6f')
    df = pd.concat([controls,pd.DataFrame(results)],ignore_index=True)
    df.to_csv(dest/'comparison.csv',index=False)
    print(df.to_string(index=False))


def run_junction_gates():
    fit_mouth()
    score()


# --- junction_patch ---
# Compare raw and background-relative patch checks; inspect failed optical intervals.


def peak(a,b,x,y,w,radius=3*PPM):
    left,top = x-w-radius,y-w-radius
    if left<0 or top<0 or x+w+radius>=a.shape[1] or y+w+radius>=a.shape[0]:
        return None
    patch = a[y-w:y+w+1,x-w:x+w+1]
    search = b[top:y+w+radius+1,left:x+w+radius+1]
    scores = cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
    _,val,_,(u,v) = cv2.minMaxLoc(scores)
    scores[max(v-4,0):v+5,max(u-4,0):u+5] = -1
    if val<.8 or val-scores.max()<.06:
        return None
    return x+u-radius, y+v-radius


def match(a,b,x,y,w):
    f = peak(a,b,x,y,w)
    r = peak(b,a,*f,w) if f is not None else None
    if r is None or np.hypot(x-r[0],y-r[1])>1:
        return np.nan,np.nan
    return f[0]-x,f[1]-y


def check():
    table = pd.read_csv(dest/'motion-check.csv')
    failed = table[~table.disagreement_px.le(8)]
    matrix = stabilization()
    support = cv2.imread(str(dest/'surface.png'),0).astype('float32')
    stamps = set(table.source_frame)|set(table.next_frame)
    seq = {f:g for f,g in table.groupby('next_frame')}
    step, = (table.next_frame-table.source_frame).unique()
    rows = []
    w,h = 172,110
    page = np.full((h*((len(failed)+1)//2),w*6,3),BG,np.uint8)
    idx = {i:j for j,i in enumerate(failed.index)}
    labels = []
    middle = dict()
    for f,raw in images(stamps|set(failed.source_frame+step//2)):
        im = plane(raw,matrix[f])
        if f not in stamps:
            middle[f] = im
            continue
        now = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        diff = now.astype('float32')-support
        if f in seq:
            for r in seq[f].itertuples():
                if r.source_frame!=prev:
                    raise ValueError('Discontinuous pair')
                x,y = round(r.x)-box[0],round(r.y)-box[1]
                half = round(PPM*(.75 if r.class_name=='motorcycle' else 1.25))
                data = [r.Index]
                for a,b in [(gray,now),(adv,diff)]:
                    dx,dy = match(a,b,x,y,half)
                    data.extend([dx,dy,np.hypot(dx-r.dx,dy-r.dy)])
                rows.append(data)
                if r.Index not in idx:
                    continue
                i,j = divmod(idx[r.Index],2)
                e = r.disagreement_px
                err = f'{e:.1f} px' if np.isfinite(e) else 'no flow'
                labels.append(text(j*w*3+8,i*h+12,f'{r.track_id}    {prev} / {prev+step//2} / {f}    {err}',15,INK))
                for m,t in enumerate([last,middle[f-step//2],im]):
                    top,left = i*h+24,j*w*3+w*m
                    page[top:top+84,left:left+w-2] = t[y-42:y+42,x-w//2:x+w//2-2]
        prev,gray,adv,last = f,now,diff,im
    titles(page,labels)
    save(dest/'intervals.jpg',page)
    matches = pd.DataFrame(rows,columns='row raw_dx raw_dy raw_px fg_dx fg_dy fg_px'.split())
    result = table.join(matches.set_index('row'))
    result.to_csv(dest/'patch-check.csv',index=False,float_format='%.5f')
    for key in ['disagreement_px','raw_px','fg_px']:
        p = result[key]
        print(key,len(p),p.notna().sum(),p.median(),p.gt(8).sum(),p.max())
    print(result.loc[failed.index,['track_id','source_frame','disagreement_px','raw_px','fg_px']].round(1).to_string(index=False))


def run_junction_patch():
    cv2.setNumThreads(2)
    check()


# --- junction_map ---
# Serialize measured transition lines, observed context runs and timing on the L4 map.


def observations(ends,k,e,stride):
    in_leg,out_leg = ends.loc['in'],ends.loc['out']
    # Show the older primary context too when a different, closer observation
    # exists. All extensions must still consist entirely of the same piece.
    origin = int(e.in_stamp) if pd.notna(e.in_stamp) else e.entry_frame
    exit = int(e.out_stamp) if pd.notna(e.out_stamp) else e.exit_frame
    lo,hi = origin-3*stride,exit+3*stride
    if pd.notna(in_leg['first']):
        lo = min(lo,int(in_leg['first']))
    if pd.notna(out_leg['last']):
        hi = max(hi,int(out_leg['last']))
    p = k[k.piece.eq(e.piece)&k.source_frame.between(lo,hi)].copy()
    if not np.array_equal(p.source_frame,np.arange(lo,hi+1,stride)):
        raise ValueError('Discontinuous approach')
    p['phase'] = np.select([p.source_frame<e.entry_frame,p.source_frame.eq(e.entry_frame),
                            p.source_frame.eq(e.exit_frame),p.source_frame>e.exit_frame],
                           ['approach','entry','exit','departure'],'traversal')
    p['route'] = e.origin+' > '+e.destination
    p['turn'] = e.movement
    p['path_m'] = distance(p[['x','y']].values)/PPM
    p['evidence'],p['evidence_basis'] = '',''
    for end,r in ends.iterrows():
        if pd.isna(r.label):
            continue
        ok = p.source_frame.between(r['first'],r['last'])
        if not p.link[ok].eq(r.link).all() or not p.travel[ok].eq(end).all():
            raise ValueError('Crossing arms')
        p.loc[ok,'evidence'] = r.label
        p.loc[ok,'evidence_basis'] = r.basis
    fields = ('track_id piece path_id source_frame time_s class_name phase route turn x y lon lat '
              'path_m state link travel where basis measured_lane evidence evidence_basis').split()
    return p[fields].rename(columns={'state':'source_state','where':'source_side',
                                     'basis':'source_basis'})


def line(g,role,**attrs):
    return feature(role,'LineString',transform(TO_EN,g[['x','y']]),
                   first_frame=int(g.source_frame.iloc[0]),last_frame=int(g.source_frame.iloc[-1]),
                   n=len(g),**attrs)


def bands():
    for arm,r in layout().items():
        a,b = r['near'],r['rim']
        l,h = r['lo']*r['sign'],r['hi']*r['sign']
        xy = np.array([[l,a],[h,a],[h,b],[l,b],[l,a]])
        if arm==A:
            xy = xy[:,::-1]
        yield feature('gate reference','Polygon',transform(TO_EN,xy),
                      link=arm,basis='active 5-95%' if arm==A else 'estimated opening')
        low,high = unresolved(r)
        zone = np.array([[l,low],[h,low],[h,high],[l,high],[l,low]])
        if arm==A:
            zone = zone[:,::-1]
        yield feature('unresolved split','Polygon',transform(TO_EN,zone),link=arm)


def gate_ranges(k,stride,events):
    """Keep all four nearest positions, including weak or out-of-opening cases.

    The envelope varies both the frame and the reference geometry. It is not
    a probability interval. Never fill a missed gate sample from an older one.
    """
    rows = []
    seen = cross_sections(k)
    for e,end,gate,arm,leg in legs(k,events,stride):
        r = layout()[arm]
        refs = [(r['near'],r['rim'],.5),*r['compare'],*r.get('surfaces',[])]
        part = leg.iloc[:4]
        if len(part)!=4 or part.source_frame.iloc[0]!=gate:
            raise ValueError('Incomplete context')
        for i in part.index:
            row = dict(source_frame=int(k.at[i,'source_frame']),piece=e.piece,gate_end=end)
            if i in seen.index:
                if seen.at[i,'gate']!=arm:
                    raise ValueError('Different gate')
                pos = seen.at[i,'across']
                points = [(pos-a)/(b-a) for a,b,_ in refs]
                row.update(opening_min=min(points),opening_max=max(points),
                           split_min=seen.at[i,'low'],split_max=seen.at[i,'high'])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    k,stride,events = original()
    bounds = gate_ranges(k,stride,events)
    old = json.loads((out/'network.geojson').read_text())
    references = {'estimated link','lane','painted edge','side approach'}
    items = [z for z in old['features'] if z['properties']['role'] in references]
    items.extend(bands())
    ends = pd.read_csv(dest/'endpoints.csv')
    shapes = pd.read_csv(dest/'shapes.csv')
    shape = shapes[shapes['set'].eq('main')&shapes.method.eq('direction')&shapes.cut.eq(.2)].set_index('piece')
    audit = pd.read_csv(dest/'patch-check.csv')
    audit['interval'] = np.select([
        audit.disagreement_px.le(8),
        audit.disagreement_px.gt(8)&(audit.raw_px.le(8)|audit.fg_px.le(8)),
        audit.disagreement_px.gt(8),
        audit.raw_px.le(8)|audit.fg_px.le(8)],
        ['flow','conflict, patch supports','conflict','patch only'],'no check')
    groups,summary = [],[]
    for e in events.itertuples():
        g = ends[ends.piece.eq(e.piece)&ends.entry_frame.eq(e.entry_frame)].set_index('end')
        p = observations(g,k,e,stride)
        motion = audit[audit.piece.eq(e.piece)&audit.source_frame.between(
            e.entry_frame-3*stride,e.exit_frame+2*stride)]
        p = p.merge(motion[['source_frame','next_frame','interval']],on='source_frame',
                    how='left',validate='one_to_one')
        groups.append(p)
        a,b = g.loc['in'],g.loc['out']
        q = p[p.source_frame.between(e.entry_frame,e.exit_frame)]
        h = shape.loc[e.piece]
        age = g.age_s.max() if g.label.notna().all() else None
        tag = dict(track_id=e.track_id,piece=e.piece,path_id=e.path_id,origin=e.origin,
                   destination=e.destination,movement=e.movement,entry_frame=e.entry_frame,
                   exit_frame=e.exit_frame,stride=stride)
        stats = dict(**tag,seconds=(e.exit_frame-e.entry_frame)/FPS,
                     observed_m=float(q.path_m.iloc[-1]-q.path_m.iloc[0]),
                     baseline_both=pd.notna(e.in_label) and pd.notna(e.out_label),
                     both=age is not None,at_gates=bool(age==0),
                     recent=bool(age is not None and age<=1),shape_nearest=h.nearest,
                     shape_clear=bool(h.resolved),shape_margin_px=float(h.margin_px),
                     motion_intervals=len(motion),
                     motion_conflicts=int(motion.interval.str.startswith('conflict').sum()),
                     motion_unconfirmed=int(motion.interval.isin(['no check','conflict']).sum()))
        for end,r in g.iterrows():
            for key in ['label','basis','age_s','reason','stamp']:
                v = r[key]
                if key=='stamp' and pd.notna(v):
                    v = int(v)
                stats[end+'_'+key] = None if pd.isna(v) else v
            band = bounds[bounds.piece.eq(e.piece)&bounds.gate_end.eq(end)]
            n = int(band.opening_min.notna().sum())
            stats[end+'_opening_samples'] = n
            stats[end+'_opening_min'] = float(band.opening_min.min()) if n==4 else None
            stats[end+'_opening_max'] = float(band.opening_max.max()) if n==4 else None
            if pd.notna(r.label):
                used = p[p.source_frame.between(r['first'],r['last'])]
                items.append(line(used,'stable evidence',**tag,end=end,label=r.label,
                                  basis=r.basis,age_s=float(r.age_s)))
        summary.append(stats)
        items.append(line(q,'observed crossing',**stats))
        items.append(line(p,'with approaches',**tag))
    frame = pd.concat(groups,ignore_index=True)
    frame = frame.merge(bounds,on=['source_frame','piece'],how='left',validate='one_to_one')
    if frame.gate_end.count()!=len(bounds):
        raise ValueError('Missing reference ranges')
    frame['next_frame'] = frame.next_frame.astype('Int64')
    frame.to_csv(dest/'samples.csv',index=False,float_format='%.8f')
    result = pd.DataFrame(summary)
    for field in ['in_stamp','out_stamp']:
        result[field] = result[field].astype('Int64')
    result.to_csv(dest/'transitions.csv',index=False,float_format='%.5f')
    layer = dict(type='FeatureCollection',name='Observed junction transitions',
                 calibration=cal,attribution=old['attribution'],features=items)
    (dest/'junction.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))
    print('Source positions',len(frame),'features',len(items))
    print(result.groupby(['origin','destination'])[
          ['baseline_both','both','recent','at_gates','shape_clear']].sum().to_string())
    print(frame.interval.value_counts().to_dict())


def run_junction_map():
    main()


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "junction_views": run_junction_views,
        "junction_paths": run_junction_paths,
        "junction_motion": run_junction_motion,
        "junction_gates": run_junction_gates,
        "junction_patch": run_junction_patch,
        "junction_map": run_junction_map,
    })
