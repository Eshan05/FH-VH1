"""New time splits and all motion-feasible alternatives, not just nearest."""
import sys

from continuity_pixels import patches, evidence
from continuity_links import Path, test, PPM
from continuity_score import control
from continuity_order import MAX_MISSING, trial as order
from continuity_source import pd, np, clips, out, stride, cv2

trial = out/'challenge'


def trials(t):
    by_time = {}
    pieces = []
    for _,g in t.sort_values(['track_id','source_frame']).groupby('piece'):
        if len(g)<5:
            continue
        if g.track_id.nunique()!=1 or not g.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Non-contiguous piece')
        tag,small = int(g.track_id.iloc[0]),bool(g.class_name.eq('motorcycle').all())
        f,xy = g.source_frame.to_numpy(),g[['x','y']].to_numpy()
        pieces.append((tag,small,f,xy))
        for j in range(len(g)-4):
            b = Path(tag,small,f[j:j+5],xy[j:j+5])
            by_time.setdefault((f[j],small),[]).append((b,b.velocity(True)))
    for tag,small,times,xy in pieces:
        for gap in range(MAX_MISSING+1):
            n = len(xy)-gap
            if n<10:
                continue
            for i in sorted({round(n/3),round(2*n/3)}-{n//2}):
                if i<5 or i>n-5:
                    continue
                a = Path(tag,small,times[i-5:i],xy[i-5:i])
                t = times[i+gap]
                u = a.velocity(False)
                targets = by_time[t,small]
                # A necessary upper bound from continuity_links.test, so the
                # prefilter cannot discard an eligible wrong successor.
                predicted = a.xy[-1]+u*(gap+1)
                offsets = np.array([b.xy[0] for b,v in targets])-predicted
                possible = np.linalg.norm(offsets,axis=1)<=PPM*(1.05+.25*gap)+1e-6
                hits = []
                for j in np.flatnonzero(possible):
                    b,v = targets[j]
                    if test(a,b,u,v) is not None:
                        hits.append(b.tag)
                yield dict(a=tag,small=small,end=a.end,start=t,gap=gap,
                           same=tag in hits,alternatives=len(targets)-1,
                           rivals=' '.join(str(k) for k in hits if k!=tag))


def generate():
    trials_table = pd.DataFrame([dict(clip=c.name,**row) for c in clips('other')
                                 for row in trials(control(c,'boxes'))])
    keys = ['clip','a','end','start']
    m = pd.read_csv(order/'controls.csv')
    if trials_table.duplicated(keys).any() or len(trials_table.merge(m,on=keys)):
        raise ValueError('Repeated control')
    trials_table.to_csv(trial/'splits.csv',index=False)
    trials_table['wrong'] = trials_table.rivals.str.split().str.len()
    print(trials_table.groupby('gap').agg(n=('same','size'),same=('same','sum'),
          alternatives=('alternatives','sum'),wrong=('wrong','sum')))


def examine():
    cv2.setNumThreads(2)
    rows = pd.read_csv(trial/'splits.csv',keep_default_na=False)
    results = []
    for clip in clips('other'):
        target = trial/f'pixels-{clip.name}.csv'
        if target.exists():
            results.append(pd.read_csv(target))
            continue
        todo,meta = [],[]
        for z in rows[rows['clip'].eq(clip.name)].itertuples():
            for b in ([z.a] if z.same else [])+[int(k) for k in z.rivals.split()]:
                left = [(z.a,f) for f in range(z.end-2*stride,z.end+1,stride)]
                right = [(b,f) for f in range(z.start,z.start+3*stride,stride)]
                meta.append(dict(clip=clip.name,a=z.a,b=b,kind='same' if b==z.a else 'swap',
                                 gap=z.gap,small=z.small,end=z.end,start=z.start))
                todo.append((z,left,right))
        src = control(clip,'boxes')
        samples = patches(clip,src,todo)
        print('Extra windows',clip.name,len(todo),len(samples),flush=True)
        for record,(z,left,right) in zip(meta,todo,strict=True):
            record.update(evidence([samples[k] for k in left],[samples[k] for k in right],z.small))
        del samples
        q = pd.DataFrame(meta)
        q.to_csv(target,index=False)
        results.append(q)
    t = pd.concat(results)
    t.to_csv(trial/'matches.csv',index=False)
    print(t.groupby('kind').distinct.agg(['size','sum']))
    print(t[t.kind.eq('swap')].sort_values('strong',ascending=False).head(16).round(2).to_string(index=False))


if __name__=='__main__':
    trial.mkdir(exist_ok=True)
    if not (trial/'splits.csv').exists():
        generate()
    if 'pixels' in sys.argv:
        examine()
