"""Position-first reference checks; marks and IDs are never inputs to tracking."""
from pathlib import Path

from continuity_source import clips, np, pd, primary, stride
from junction_boxes import trial as alt5
from continuity_boxes import trial
from junction_compare import matches
from junction_routes import passages
from junction_gates import cross_sections, WINDOWS, FPS
from east_extent import outer

here = Path(__file__).parent


def control(clip,mode):
    if mode=='original':
        return clip.original()
    folder = trial if clip.name==primary else alt5
    g = pd.read_csv(folder/f'input-{clip.name}.csv')
    return g[~g.class_name.isin(['person','bicycle'])].reset_index(drop=True)


def anchors(clip):
    if clip.name==primary:
        for r in pd.read_csv(here/'continuity_marks.csv').itertuples():
            frames = [r.seed,r.one,r.three,r.five]
            for i,(t,d) in enumerate(zip(frames,[0,1,3,5],strict=True)):
                yield r.original,r.appearance,d,t,getattr(r,f'x{d}'),getattr(r,f'y{d}')
    else:
        m = pd.read_csv(here/'continuity_separate.csv')
        for r in m[m['clip'].eq(clip.name)].itertuples():
            for i in range(3):
                yield r.body,r.kind,i,getattr(r,f'f{i}'),getattr(r,f'x{i}'),getattr(r,f'y{i}')


def nearest(g,x,y,tol):
    if not np.isfinite(x+y):
        return None,None,None
    if g is None or g.empty:
        return None,None,0
    d = np.hypot(g.x-x,g.y-y)
    nearest = d.idxmin()
    err = float(d.loc[nearest])
    return (int(g.loc[nearest,'track_id']) if err<=tol else None),err,int((d<=tol).sum())


def check(clip,t,mode):
    table = dict(tuple(t.groupby('source_frame')))
    seq = dict(tuple(t.groupby('track_id')))
    marks = list(anchors(clip))
    for tol in (8,12,16):
        for tag,kind,idx,f,x,y in marks:
            assert f in clip.frames
            actual,err,n = nearest(table.get(f),x,y,tol)
            if idx==0:
                seed,origin = actual,f
                assert seed is not None or np.isfinite(x+y)
            state = ('unlabelled' if n is None else 'missing' if actual is None or seed is None
                     else 'different' if seed!=actual else 'same')
            if idx==0:
                state='seed'
            continuous = False
            if state=='same':
                a = seq[seed].source_frame
                continuous = a.between(origin,f).sum()==1+(f-origin)//stride
            yield dict(mode=mode,clip=clip.name,tol=tol,case=str(tag),kind=kind,index=idx,frame=f,
                       x=x,y=y,seed=seed,actual=actual,err=err,nearby=n,status=state,continuous=continuous)


def report(rows,folder):
    t = pd.DataFrame(rows)
    for col in ['seed','actual','nearby']:
        t[col] = t[col].astype('Int64')
    t['group'] = np.where(t['clip'].eq(primary),'stops','other')
    folder.mkdir(exist_ok=True,parents=True)
    t.to_csv(folder/'landmarks.csv',index=False,float_format='%.4f')
    v = t[~t.status.isin(['seed','unlabelled'])].copy()
    v['matched'] = v.status.eq('same')
    a = v.groupby(['group','mode','tol'])
    s = a.status.value_counts().unstack(fill_value=0)
    s['labelled'] = a.size()
    s['no_gap'] = a.continuous.sum()
    full = v.groupby(['group','mode','tol','clip','case']).matched.all()
    s['all_visible'] = full.groupby(level=[0,1,2]).sum()
    s.to_csv(folder/'pairs.csv')
    print(s.to_string())
    sub = v[(v.tol==12)&(v['group']=='other')]
    specific = sub.groupby(['mode','clip']).status.value_counts().unstack(fill_value=0)
    specific.to_csv(folder/'per-clip.csv')
    print(specific.to_string())
    hits = t[t.tol.eq(12)&t.actual.notna()]
    repeats = hits.groupby(['mode','clip','actual']).case.transform('nunique')>1
    hits[repeats].to_csv(folder/'shared-ids.csv',index=False)
    print('Marks sharing track numbers with other cases:',int(repeats.sum()))


def qualified(clip,t):
    omit = [i for i,(a,b) in enumerate(WINDOWS)
            if clip.frames[0]/FPS<b and clip.frames[-1]/FPS>a]
    if len(omit)>1:
        raise ValueError('Survey overlap')
    q = cross_sections(t,mode='motion',omit_window=omit[0] if omit else None)
    return list(passages(t,q,clip.name))


def movements(before,after,folder):
    entries = []
    for p,q,status,m in matches(before,after):
        z = p or q
        entries.append(dict(clip=int(z.clip),status=status,before=p.track if p else None,
                     after=q.track if q else None,old=p.name if p else '',new=q.name if q else '',
                     begin=z.path.source_frame.iloc[0],end=z.path.source_frame.iloc[-1],**m))
    a = pd.DataFrame(entries)
    a.to_csv(folder/'comparisons.csv',index=False)
    print(pd.crosstab(a['clip'],a.status))
    print(a[~a.status.eq('same')].round(2).head(20).to_string(index=False))


def boxes():
    data = []
    for clip in clips():
        for mode in ['original','boxes']:
            t = control(clip,mode)
            data.extend(check(clip,t,mode))
            if clip.name==primary:
                paths = qualified(clip,t)
                if mode=='original':
                    before = paths
                else:
                    movements(before,paths,trial)
                s = pd.DataFrame(outer(t))
                s.to_csv(trial/f'{mode}-sections.csv',index=False)
                print(mode,'entry, exit, both',s.upstream.notna().sum(),s.downstream.notna().sum(),
                      len(s.dropna()))
    report(data,trial)


if __name__=='__main__':
    boxes()
