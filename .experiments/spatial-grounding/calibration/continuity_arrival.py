"""Anchor a stationary chain in evidence of a recent arrival, not static clutter."""
from continuity_stop import trial as first
from continuity_source import out,clips,pd,np,stride,primary
from continuity_links import PPM,exclusive
from continuity_long import relabel
from continuity_score import qualified,movements,check,report,control

trial = out/'arrival'


def arrived(xy,times,end):
    recent = (times<=end)&(times>=end-10*stride)
    p = xy[recent]
    if len(p)<10:
        return False
    return np.linalg.norm(p[-1]-p[0])>=2*PPM


def assess(t,p):
    riders = t[t.class_name.eq('motorcycle')]
    paths = {k:(g[['x','y']].values,g.source_frame.values) for k,g in riders.groupby('track_id')}
    at = {f:(g.track_id.values,g[['x','y']].values) for f,g in riders.groupby('source_frame')}
    def clear(z):
        for f,x,y in [(z.end,z.x0,z.y0),(z.start,z.x1,z.y1)]:
            ids,xy = at[f]
            # Hide both unused parts of a synthetic swap: neither endpoint
            # can exploit simultaneous visibility of the two ID numbers.
            other = xy[(ids!=z.a)&(ids!=z.b)]
            if np.any(np.linalg.norm(other-[x,y],axis=1)<=PPM):
                return False
        return True
    p = p.copy()
    p['arrival'] = [arrived(*paths[z.a],z.end) for z in p.itertuples()]
    p['clear'] = [clear(z) for z in p.itertuples()]
    p['proposed'] = p.status.eq('supported')&p.clear
    p['accepted'] = False
    if not len(p):
        return p
    if not p.kind.eq('natural').all():
        p['accepted'] = p.proposed&p.arrival
        return p
    unique = exclusive(p[p.proposed])
    active = set()
    for i,row in unique.sort_values('end').iterrows():
        if row.arrival or row.a in active:
            p.loc[i,'accepted'] = True
            active.add(row.b)
    return p


def run():
    trial.mkdir(exist_ok=True)
    raw = pd.read_csv(first/'links.csv')
    decisions = []
    for c in clips():
        v = raw[raw['clip']==c.name]
        parent = pd.read_csv(out/'spaced'/f'input-{c.name}.csv')
        decisions.append(assess(parent,v[v.kind.eq('natural')]))
        if c.name!=primary:
            decisions.append(assess(control(c,'boxes'),v[~v.kind.eq('natural')]))
    data = pd.concat(decisions)
    data.to_csv(trial/'decisions.csv',index=False)
    print(data.groupby('kind').agg(close=('arrival','size'),moving=('arrival','sum'),
                                  visual=('proposed','sum'),final=('accepted','sum')))
    print(data[data.kind.ne('same')&data.accepted][['clip','a','b','end','start','gap','kind','arrival']])
    if (data.kind.eq('other')&data.accepted).any():
        raise ValueError('Swapped succession succeeded')
    before,after,labels = [],[],[]
    for c in clips():
        q = pd.read_csv(out/'spaced'/f'input-{c.name}.csv')
        v = relabel(q,data[data['clip'].eq(c.name)&data.kind.eq('natural')&data.accepted])
        v.to_csv(trial/f'input-{c.name}.csv',index=False)
        before.extend(qualified(c,q))
        after.extend(qualified(c,v))
        labels.extend(check(c,v,'arrival'))
    report(labels,trial)
    movements(before,after,trial)


if __name__=='__main__':
    run()
