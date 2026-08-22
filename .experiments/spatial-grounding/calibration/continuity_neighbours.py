"""Check a visual restart against other actual traffic, not a lane prediction."""
from continuity_source import out, pd, np, clips
from continuity_links import PPM, exclusive
from continuity_gaps import read
from continuity_score import control

trial = out/'neighbours'


def order_witnesses(at,left,right,excluded):
    delta = right-left
    if np.linalg.norm(delta)<2*PPM:
        return None,None
    axis = delta/np.linalg.norm(delta)
    normal = np.array([-axis[1],axis[0]])
    pairs = []
    for (ids,points,pieces),centre in zip(at,(left,right),strict=True):
        longitudinal = (points-centre)@axis
        lateral = (points-centre)@normal
        mask = ((np.abs(lateral)<=PPM)&(np.abs(longitudinal)>=2*PPM)&
                (np.abs(longitudinal)<=12*PPM)&~np.isin(ids,excluded))
        def closest(sign):
            indices = np.flatnonzero(mask & (sign*longitudinal>0))
            if not len(indices):
                return
            i = indices[np.abs(longitudinal[indices]).argmin()]
            return int(ids[i]),int(pieces[i])
        pairs.append((closest(1),closest(-1)))
    # A piece never carries over a missing sample. A common ID number
    # on two different pieces is not a witness.
    return tuple(a[0] if a and a==b else None for a,b in zip(*pairs))


def check(c,kind,w):
    t = read(c) if kind=='natural' else control(c,'boxes')
    t = t[t.class_name!='motorcycle']
    by_time = {f:(g.track_id.values,g[['x','y']].values,g.piece.values) for f,g in t.groupby('source_frame')}
    point = {(p.track_id,p.source_frame):np.array([p.x,p.y]) for p in t.itertuples()}
    keys = ['clip','a','end','start']
    paired = w[~w.kind.eq('nearest')].merge(w[w.kind.eq('nearest')],on=keys,
              suffixes=('','_alt'),validate='one_to_one')
    if 2*len(paired)!=len(w):
        raise ValueError('Need paired controls')
    rows = []
    for z in paired.itertuples():
        times = [by_time[z.end],by_time[z.start]]
        excluded = [z.a,z.b,z.b_alt]
        for swap in [False,True]:
            tag,ref = (z.b_alt,z.b) if swap else (z.b,z.b_alt)
            n,m = (z.votes_alt,z.votes) if swap else (z.votes,z.votes_alt)
            margin = z.score-z.score_alt
            if swap:
                margin = -margin
            wide = z.wide_alt if swap else z.wide
            ahead,behind = order_witnesses(times,point[z.a,z.end],point[tag,z.start],excluded)
            visual = n>=3 and wide>=1 and m<3 and margin>=.06
            rows.append(dict(clip=c.name,kind='rival' if swap else z.kind,a=z.a,b=tag,
              end=z.end,start=z.start,opponent=ref,compact=n,wide=wide,rival=m,margin=margin,
              visual=visual,front=ahead,rear=behind,
              corroborated=visual and ahead is not None and behind is not None))
    return rows


def run():
    trial.mkdir(exist_ok=True)
    results = []
    for kind in ['natural','test']:
        w = pd.read_csv(out/'centres'/f'windows-{kind}.csv')
        for c in clips():
            q = w[w['clip']==c.name]
            if len(q):
                results.extend(check(c,kind,q))
    y = pd.DataFrame(results)
    nat = pd.read_csv(out/'centres'/'natural.csv')
    keys = ['clip','a','b','end','start']
    natural = y[y.kind.eq('natural')].merge(nat[keys+['clear']],on=keys,validate='one_to_one')
    if len(natural)!=len(nat):
        raise ValueError('Lost a motion candidate')
    print(y.groupby('kind').agg(n=('a','size'),visual=('visual','sum'),agree=('corroborated','sum')))
    print(natural.round(2).to_string(index=False))
    y.to_csv(trial/'tests.csv',index=False)
    if y.loc[y.kind.isin(['rival','swap']),'corroborated'].any() or not y.loc[y.kind.eq('same'),'corroborated'].any():
        print('Insufficient positive support or a wrong match. Not released.')
        return
    natural['selected'] = False
    for _,p in natural[natural.clear&natural.corroborated].groupby('clip'):
        natural.loc[exclusive(p).index,'selected'] = True
    natural.to_csv(trial/'decisions.csv',index=False)


if __name__=='__main__':
    run()
