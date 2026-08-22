"""Check uninterrupted eastbound traffic against the existing outer sections."""
import numpy as np
import pandas as pd

from approach_views import TO_EN, transform, WINDOWS, FPS
from east_approach import INBOUND, OUTBOUND, section, save_layer
from east_replay import dest, run, schedule, stride, repo
from junction_gates import cross_sections
from junction_routes import passages
from road_flow import feature


def check_prefix():
    # Compare raw centres, not rounded map coordinates. Numeric ID equality by
    # itself is not enough: a restart can reuse the same IDs on other vehicles.
    old = pd.read_csv(repo/'artifacts/l3/approach30/tracking/tracks.csv')
    new = pd.read_csv(run/'tracks.csv')
    keys = ['source_frame','track_id']
    early = new[new.source_frame<=old.source_frame.max()]
    a = old[keys+['class_name','center_x','center_y']].merge(
        early, on=keys, how='outer', validate='1:1', indicator=True)
    a['raw_px'] = np.hypot(a.center_x-a.x, a.center_y-a.y)
    # The old CSV saved two decimal places per coordinate.
    a['agrees'] = (a._merge.eq('both') & a.raw_px.le(.01)
                   & a.class_name_x.eq(a.class_name_y))
    result = a.groupby('track_id').agg(first=('source_frame','min'),last=('source_frame','max'),
        rows=('source_frame','size'),matched=('agrees','sum'),max_px=('raw_px','max'))
    result.to_csv(dest/'prefix.csv',float_format='%.7f')
    print('Raw prefix: old, new, matched, total, max diff',
          len(old),len(early),a.agrees.sum(),len(a),a.raw_px.max())
    return result


def bracket(g, probe):
    """Find real samples on either side of a measured section, never fill a gap."""
    x,y,f = (g[name].to_numpy() for name in ['x','y','source_frame'])
    crossing = (x[:-1]<=probe.x) & (x[1:]>=probe.x) & (x[1:]>x[:-1])
    start,stop = sorted([probe.median_y,probe.edge_y])
    inside = (y>=start)&(y<=stop)
    pair = np.flatnonzero(crossing & inside[:-1] & inside[1:] & (np.diff(f)==stride))
    return int(f[pair[0]]) if len(pair) else None


def results(t, clip, stamps):
    # Use the unchanged main road gates and omit overlapping survey windows
    # from side A. Gate qualification doesn't use the candidate's final route.
    overlaps = [i for i,(a,b) in enumerate(WINDOWS) if stamps[0]/FPS<b and stamps[-1]/FPS>a]
    if len(overlaps)>1:
        raise ValueError('Unexpected survey overlap')
    q = cross_sections(t,mode='motion',omit_window=overlaps[0] if overlaps else None)
    start = section(INBOUND).iloc[0]
    finish = section(OUTBOUND).iloc[-1]
    for visit in passages(t,q,clip):
        if visit.origin!=INBOUND:
            continue
        g = t[t.piece.eq(visit.piece)].sort_values('source_frame')
        if g.track_id.nunique()!=1 or not g.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Discontinuous source')
        entry,exit = visit.path.source_frame.iloc[[0,-1]]
        before = g[g.source_frame<=entry]
        after = g[g.source_frame>=exit]
        upstream = bracket(before,start)
        through = visit.destination==OUTBOUND
        downstream = bracket(after,finish) if through else None
        reaches = bool(through and before.x.min()<=start.x and after.x.max()>=finish.x)
        full = bool(upstream is not None and downstream is not None)
        data = dict(track_id=visit.track,piece=visit.piece,destination=visit.destination,
                    first=int(g.source_frame.iloc[0]),last=int(g.source_frame.iloc[-1]),
                    entry=int(entry),exit=int(exit),n=len(g),x_first=g.x.iloc[0],x_last=g.x.iloc[-1],
                    upstream=upstream,downstream=downstream,spans_x=reaches,both_sections=full)
        yield data,g


def main():
    prior = check_prefix()
    clips = schedule()
    clip, = clips
    stamps = clips[clip]
    m = pd.read_csv(run/'alignment.csv')
    if m.source_frame.tolist()!=stamps or m.residual_px.max()>1 or m.inliers.min()<250:
        raise ValueError('Check registration')
    raw = pd.read_csv(run/f'input-{clip}.csv')
    t = raw[~raw.class_name.isin(['person','bicycle'])].copy()
    print('Samples, minimum inliers, maximum residual',len(m),m.inliers.min(),m.residual_px.max())
    stats, entries = [], []
    for info,g in results(t,clip,stamps):
        xy = transform(TO_EN,g[['x','y']].values)
        entries.append(feature('eastbound approach movement','LineString',xy,
                               stride=stride,**info))
        stats.append(info)
    table = pd.DataFrame(stats)
    for col in ['upstream','downstream']:
        table[col] = table[col].astype('Int64')
    table.to_csv(dest/'movements.csv',index=False,float_format='%.6f')
    save_layer('movements',entries)
    print(table.groupby('destination').agg(
        paths=('track_id','size'),from_start=('upstream','count'),
        spans_x=('spans_x','sum'),both_sections=('both_sections','sum')))
    print(table[table.spans_x].to_string(index=False))
    for track in table[table.spans_x].track_id:
        if track in prior.index:
            print('Raw prefix for',track,prior.loc[track].to_dict())


if __name__=='__main__':
    main()
