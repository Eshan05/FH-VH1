"""Measure the outer sections before applying any intersection filters."""
import numpy as np
import pandas as pd

from east_approach import INBOUND, OUTBOUND, section
from east_replay import dest, run, schedule, stride
from east_span import bracket
from junction_gates import cross_sections, qualified, WINDOWS, FPS


def tracks():
    clips = schedule()
    clip, = clips
    raw = pd.read_csv(run/f'input-{clip}.csv')
    return raw[~raw.class_name.isin(['person','bicycle'])].sort_values(['track_id','source_frame'])


def outer(k):
    left, right = section(INBOUND).iloc[0], section(OUTBOUND).iloc[-1]
    for idx,g in k.groupby('track_id'):
        if g.x.min() > left.x and g.x.max() < right.x:
            continue
        a = bracket(g,left)
        b = bracket(g if a is None else g[g.source_frame>a],right)
        if a is None and b is None:
            continue
        yield dict(track_id=idx,kind=g.class_name.mode().iat[0],upstream=a,downstream=b)


def extent(k):
    obs = pd.DataFrame(outer(k))
    begin,end = k.source_frame.agg(['min','max'])/FPS
    exclude = [i for i,(a,b) in enumerate(WINDOWS) if begin<b and end>a]
    if len(exclude)>1:
        raise ValueError('Unexpected survey overlap')
    q = cross_sections(k,'motion',omit_window=exclude[0] if exclude else None)
    votes = qualified(q.assign(lateral='inside'),stride)
    details = []
    for v in obs.dropna().itertuples():
        g = k[k.track_id.eq(v.track_id)]
        subset = g[g.source_frame.between(v.upstream,v.downstream+stride)]
        pieces = subset.piece.unique()
        view = g[g.piece.isin(pieces)]
        s = votes[votes.piece.isin(pieces)&votes['first'].ge(v.upstream)&votes['last'].le(v.downstream)]
        at_left = s[s.link.eq(INBOUND)&s.end.eq('in')]['last'].max()
        at_right = s[s.link.eq(OUTBOUND)&s.end.eq('out')]['first'].min()
        missing = (subset.source_frame.diff().dropna()//stride-1).sum()
        details.append(dict(track_id=v.track_id,first=int(view.source_frame.iloc[0]),
                            last=int(view.source_frame.iloc[-1]),entry=at_left,exit=at_right,
                            pieces=len(pieces),observed=len(subset),missing=int(missing)))
    for name in ['upstream','downstream']:
        obs[name] = obs[name].astype('Int64')
    obs.to_csv(dest/'sections.csv',index=False)
    print('Distinct IDs crossing each section:',obs[['upstream','downstream']].count().to_dict())
    summary = obs.merge(pd.DataFrame(details,columns=[
        'track_id','first','last','entry','exit','pieces','observed','missing']),on='track_id')
    summary.to_csv(dest/'candidates.csv',index=False)
    print(summary.to_string(index=False))
    return summary


def gap_pairs(k, data):
    for row in data.itertuples():
        if not row.entry<row.exit:
            continue
        g = k[k.track_id.eq(row.track_id)&k.source_frame.between(row.entry,row.exit)]
        for j in np.flatnonzero(g.source_frame.diff().isin([2*stride,3*stride])):
            a,b = g.iloc[j-1],g.iloc[j]
            yield 'gap',a,b


if __name__=='__main__':
    extent(tracks())
