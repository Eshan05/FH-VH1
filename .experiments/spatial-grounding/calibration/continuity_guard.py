"""Hold the graph fixed and veto weak joins. Short links are not pixel proof."""
import sys
from continuity_order import ordered, assess, trial as order
from continuity_pixels import trial as pixels
from continuity_source import out, pd, np
from continuity_links import PPM
from continuity_score import control


def guard(scores,strict=False):
    if strict:
        return scores.distinct
    return scores.distinct | (scores.gap.le(5)&scores.strong.ge(.60))


def select(clip,q,strict):
    metrics = pd.read_csv(pixels/f'matches-{clip.name}.csv')
    v = metrics[metrics.kind.eq('natural')].set_index('ref').loc[q.index]
    if not (q.a.eq(v.a)&q.b.eq(v.b)&q.end.eq(v.end)&q.start.eq(v.start)).all():
        raise ValueError('Pixel measures do not correspond to the motion graph')
    s = control(clip,'boxes').groupby('track_id')[['x','y']]
    disp = (s.max()-s.min())
    spans = np.hypot(disp.x,disp.y)
    q['span'] = np.maximum(q.a.map(spans),q.b.map(spans))
    for col in ['votes','strong','median','distinct','gap']:
        q[col] = v[col]
    q['ordered'] = q.index.isin(ordered(q).index)
    q['support'] = np.where(q.distinct,'two-way',
                       np.where(guard(q),'motion, not vetoed','weak or too long'))
    return q[q.ordered & q.span.ge(2*PPM) & guard(q,strict)]


def evaluate(mode):
    directory = out/mode
    if (directory/'links.csv').exists():
        raise FileExistsError(directory)
    assess(lambda c,q:select(c,q,mode=='strict'),directory,mode)
    a = pd.read_csv(directory/'links.csv')
    print(a[a.accepted].groupby(['clip','support']).size())


def challenge():
    m = pd.read_csv(order/'controls.csv')
    src = pd.read_csv(pixels/'matches.csv')
    s = src[~src.kind.eq('natural') & src.gap.le(8)].copy()
    a = pd.read_csv(out/'challenge'/'splits.csv')
    p = pd.read_csv(out/'challenge'/'matches.csv')
    entries = []
    for name,v,n,nr in [('middle',s,m.kind.eq('same').sum(),m.kind.eq('swap').sum()),
                        ('shift',p,len(a),a.alternatives.sum())]:
        v['strict'] = guard(v,True)
        v['guarded'] = guard(v)
        for kind,amount in [('same',n),('swap',nr)]:
            q = v[v.kind.eq(kind)]
            entries.append(dict(location=name,kind=kind,compared=amount,motion=len(q),
                                strict=q.strict.sum(),guarded=q.guarded.sum()))
    report = pd.DataFrame(entries)
    report.to_csv(out/'challenge'/'decisions.csv',index=False)
    print(report.to_string(index=False))
    print(p[p.kind.eq('swap') & p.guarded].round(2).to_string(index=False))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode in ('strict','guarded'):
            evaluate(mode)
        elif mode=='challenge':
            challenge()
        else:
            raise ValueError(mode)
