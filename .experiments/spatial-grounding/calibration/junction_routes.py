"""Does the shape inside the intersection support the gate pair? No endpoint imputation."""
from dataclasses import dataclass

from junction_paths import original
from junction_checks import schedule,load
from junction_transfer import stress,challenge,stride,returns,turns
from junction_gates import cross_sections,qualified
from junction_views import np,pd,dest,out,PPM,FPS,WINDOWS
from road_metrics import distance,along,medoid
from approach_edges import width_prior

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


def main():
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


if __name__=='__main__':
    import sys
    stress_test() if '--stress' in sys.argv else main()
