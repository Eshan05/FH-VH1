"""A geometric gate is not a lane. Only the observed four-sample runs can vote."""
from functools import lru_cache
from approach_modes import faces, EDGE, BAND_GUARD
from approach_views import links
from junction_motion import mouth
from junction_paths import original, legs, best, summarize, DWELL
from junction_views import cv2, np, pd, dest, box, base, WINDOWS, FPS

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


if __name__=='__main__':
    fit_mouth()
    score()
