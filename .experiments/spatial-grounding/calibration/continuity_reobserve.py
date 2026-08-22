"""Try the original detector on the new restarts; never use tracked flow as a box."""
import sys
from continuity_departure import trial as origin
from continuity_reviewed import trial as baseline
from continuity_gaps import score, proposals, optical, detect
from continuity_source import clips, pd, np, cv2, out, primary
from junction_holes import family

trial = out/'reobserve'


def read(c):
    return pd.read_csv(baseline/f'input-{c.name}.csv')


def tasks():
    q = pd.read_csv(origin/'decisions.csv')
    options = q[q.kind.eq('hidden')&q.linked].copy()
    avoid = set()
    tests = []
    for z in q[q.kind.eq('restart')&q.selected].itertuples():
        tests.append((z,'gap'))
        # Same size family, nearest gap length; prefer a separate clip on ties.
        g = options[(options.rider==z.rider)&~options.a.isin([z.a,z.b])].copy()
        g = g[~g.apply(lambda p:(p['clip'],p.a) in avoid,axis=1)]
        g['difference'] = abs(g.gap-z.gap)
        g['main'] = g['clip']==primary
        p = g.sort_values(['difference','main','clip','a','end']).iloc[0]
        avoid.add((p['clip'],p.a))
        tests.append((next(g.loc[[p.name]].itertuples()),'hidden'))
    frames = {c.name:dict(tuple(read(c).groupby('source_frame'))) for c in clips()}
    rows = []
    for case,(z,kind) in enumerate(tests):
        source = frames[z.clip][z.end]
        f = family(source.loc[source.track_id.eq(z.a),'class_name'].item())
        at = frames[z.clip][z.start]
        others = at[~at.track_id.isin([z.a,z.b])&at.class_name.map(family).eq(f)]
        closest = others.loc[np.hypot(others.x-z.x1,others.y-z.y1).idxmin()]
        for label,tag,x,y in [('actual',z.b,z.x1,z.y1),('swapped',closest.track_id,closest.x,closest.y)]:
            rows.append(dict(clip=z.clip,case=case,sample=kind,trial=label,track_id=z.a,
                 first=z.end,last=z.start,vehicle=f,missing=z.gap,x0=z.x0,y0=z.y0,x1=x,y1=y,
                 next_id=int(tag),test=z.test))
    return pd.DataFrame(rows)


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    if not (trial/'cases.csv').exists():
        tasks().to_csv(trial/'cases.csv',index=False)
    todo = pd.read_csv(trial/'cases.csv')
    if 'flow' in sys.argv:
        if not (trial/'cached.csv').exists():
            proposals(todo,trial)
        if not (trial/'carry.csv').exists():
            optical(todo,trial)
        score(todo,False,trial,12,read)
    if 'retile' in sys.argv:
        if not (trial/'proposals.csv').exists():
            detect(trial,matrices={f:m for c in clips() for f,m in c.mats.items()})
        score(todo,True,trial,12,read)
