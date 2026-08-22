"""Separate evidence overlay: never mutate the original samples or gate counts."""
import pandas as pd

from east_extent import tracks
from east_approach import OUTBOUND, save_layer
from east_gap import folder
from east_span import dest, schedule, results, stride, transform, TO_EN, feature


def supported(report):
    # The actual continuation must pass and its nearest same-family substitute
    # must have been tested and rejected. Missing controls are not successes.
    for _,case in report.groupby('case'):
        positive = case[case.trial.eq('actual')]
        negative = case[case.trial.eq('swapped')]
        if (len(positive) and positive.accepted.all() and not negative.accepted.any()
                and set(negative.source_frame)==set(positive.source_frame)):
            yield from positive.itertuples()


def separate(k, candidates, checks, seq):
    clip, = seq
    accepted = list(supported(checks))
    for r in candidates.itertuples():
        data = k[k.track_id.eq(r.track_id)&k.source_frame.between(r.first,r.last)].copy()
        data['source'] = 'tracker'
        expected = set(range(r.first,r.last+stride,stride))
        missed = expected-set(data.source_frame)
        extra = [a for a in accepted if a.track_id==r.track_id and a.source_frame in missed]
        if len(extra)!=len(missed) or {a.source_frame for a in extra}!=missed:
            continue
        if extra:
            more = pd.DataFrame([dict(track_id=r.track_id,class_name=r.kind,clip=clip,
                source_frame=a.source_frame,x=a.x,y=a.y,source='redetection') for a in extra])
            data = pd.concat([data,more],ignore_index=True).sort_values('source_frame')
        if not data.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Non-adjacent times in evidence')
        # Only the temporary hypothesis presented to the existing gate test
        # gets a common piece label. Original piece numbers survive in the CSV.
        gate = data.assign(piece=int(data.piece.iloc[0])).reset_index(drop=True)
        passes = [m for m,_ in results(gate,clip,seq[clip])
                  if m['destination']==OUTBOUND and m['both_sections']]
        if len(passes)!=1:
            continue
        data['piece'] = data.piece.astype('Int64')
        data['in_sections'] = data.source_frame.between(r.upstream,r.downstream+stride)
        yield data,passes[0]


def main():
    candidates = pd.read_csv(dest/'candidates.csv')
    checks = pd.read_csv(folder/'results.csv')
    layers,tables = [],[]
    for g,verified in separate(tracks(),candidates,checks,schedule()):
        print(verified)
        print(g.groupby(['in_sections','source']).size())
        tables.append(g)
        # Keep the gap obvious even in viewers that ignore feature properties.
        for _,part in g.groupby(g.source.ne(g.source.shift()).cumsum()):
            en = transform(TO_EN,part[['x','y']].values)
            shape = feature('eastbound evidence','LineString',en,
                            track_id=verified['track_id'],source=part.source.iloc[0],
                            first=int(part.source_frame.iloc[0]),last=int(part.source_frame.iloc[-1]),
                            stride=stride,samples=len(part))
            geom = shape['geometry']
            if len(part)==1:
                geom.update(type='Point',coordinates=geom['coordinates'][0])
            layers.append(shape)
    if not tables:
        raise ValueError('No complete evidence-supported candidate')
    pd.concat(tables).to_csv(dest/'evidence.csv',index=False,float_format='%.8f')
    save_layer('evidence',layers)


if __name__=='__main__':
    main()
