"""Resolve only unambiguous, time-ordered fragments; never use the visual labels."""
from continuity_links import combine, exclusive
from continuity_motion import trial as motion, controls
from continuity_score import check, control, report, movements, qualified
from continuity_source import out, clips, pd

trial = out/'ordered'
MAX_MISSING = 8


def ordered(q):
    if q.empty:
        return q
    short = q[q.steps.le(MAX_MISSING+1)]
    lookup = {(row.a,row.b):row.cut for row in short.itertuples()}
    followers = {}
    for a,b in lookup:
        followers.setdefault(a,set()).add(b)
    usable = []
    for a,b in zip(short.a,short.b):
        direct = not any((mid,b) in lookup and lookup[a,mid]<lookup[mid,b]
                         for mid in followers[a])
        usable.append(direct)
    keep = short.loc[usable]
    overlap = exclusive(keep[keep.steps.le(0)])
    rest = keep[keep.steps.gt(0)&~keep.a.isin(overlap.a)&~keep.b.isin(overlap.b)]
    return pd.concat([overlap,exclusive(rest)]).sort_index()


def assess(select,directory,mode):
    directory.mkdir(exist_ok=True,parents=True)
    data = pd.read_csv(motion/'links.csv')
    labels,records,before,after = [],[],[],[]
    for clip in clips():
        src = control(clip,'boxes')
        q = data[data['clip'].eq(clip.name)].copy()
        chosen = select(clip,q)
        records.append(q.assign(accepted=q.index.isin(chosen.index)))
        t = combine(src,chosen)
        t.to_csv(directory/f'input-{clip.name}.csv',index=False)
        labels.extend(check(clip,t,mode))
        before.extend(qualified(clip,src))
        after.extend(qualified(clip,t))
    result = pd.concat(records)
    result.to_csv(directory/'links.csv',index=False)
    print(result.groupby('clip').accepted.agg(['size','sum']))
    report(labels,directory)
    movements(before,after,directory)


if __name__=='__main__':
    assess(lambda _clip,q:ordered(q),trial,'ordered')
    checks = pd.DataFrame([dict(clip=c.name,**item) for c in clips('other')
                           for item in controls(control(c,'boxes'),range(MAX_MISSING+1))])
    checks.to_csv(trial/'controls.csv',index=False)
    print(checks.groupby(['kind','gap']).motion.agg(['size','sum']))
    print(checks[checks.motion&checks.kind.eq('swap')].head(12).to_string(index=False))
