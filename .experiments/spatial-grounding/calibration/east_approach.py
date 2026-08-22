"""All observations on the inbound eastern movement, not just completed crossings."""
import json

import pandas as pd

from approach_paths import load
from approach_modes import faces
from approach_views import base, cal, out
from east_replay import dest, stride
from junction_views import dest as junction

INBOUND = 'NW-E'
OUTBOUND = 'SE-E'


def section(link):
    parts = [g for name, _, g in faces() if name == link]
    if len(parts) != 1:
        raise ValueError('Expected one surveyed interval per carriageway')
    return parts[0].sort_values('x')


def approach():
    k, step = load()
    if step != stride:
        raise ValueError('Sample times changed')
    previous = pd.read_csv(junction/'transitions.csv')
    w = k[k.link.eq(INBOUND)].copy()
    if not w.direction.eq('E').all() or not w.travel.eq('in').all():
        raise ValueError('Link changed direction')
    if w.duplicated(['source_frame', 'track_id']).any():
        raise ValueError('Duplicate centre')

    # A continuous source piece can temporarily leave this link. Never draw
    # a line across that interval or over a gap within the same tracker ID.
    w['run'] = (w.piece.ne(w.piece.shift()) | w.source_frame.diff().ne(stride)).cumsum()
    w['in_crossing_view'] = w.piece.isin(previous.piece)
    w['other_piece_of_crossing_id'] = ~w.in_crossing_view & w.track_id.isin(previous.track_id)
    return w


def summary(w):
    q = w.groupby('run').agg(
        track_id=('track_id','first'), piece=('piece','first'), kind=('class_name','first'),
        first=('source_frame','first'), last=('source_frame','last'),
        x0=('x','first'), x1=('x','last'), samples=('source_frame','size'),
        painted=('measured_lane','count'), in_crossing_view=('in_crossing_view','first'),
        extra_fragment=('other_piece_of_crossing_id','first'))
    sec = section(INBOUND)
    q['spans_probes'] = (q.x0 <= sec.x.min()) & (q.x1 >= sec.x.max())
    return q


def save_layer(name, entries):
    layer = dict(type='FeatureCollection', name=name, calibration=cal,
                 attribution=json.loads((out/'network.geojson').read_text())['attribution'],
                 features=entries)
    (dest / (name+'.geojson')).write_text(json.dumps(layer, allow_nan=False, separators=(',',':')))


def main():
    w = approach()
    runs = summary(w)
    dest.mkdir(exist_ok=True)
    cols = ('source_frame time_s track_id piece run class_name x y lon lat link motion '
            'measured_lane reason in_crossing_view other_piece_of_crossing_id').split()
    w[cols].to_csv(dest/'observations.csv',index=False,float_format='%.8f')
    runs.to_csv(dest/'runs.csv',float_format='%.6f')
    entries = []
    for tag,g in w.groupby('run'):
        xy = g[['lon','lat']].values.tolist()
        attrs = runs.loc[tag].to_dict()
        attrs.update(run=int(tag), link=INBOUND, stride=stride)
        geom = (dict(type='LineString',coordinates=xy) if len(xy)>1 else
                dict(type='Point',coordinates=xy[0]))
        entries.append(dict(type='Feature',properties=attrs,geometry=geom))
    save_layer('approach', entries)

    lo,hi = section(INBOUND).x.agg(['min','max'])
    mid = (lo+hi)/2
    parts = {'all':w, 'upstream':w[w.x.between(lo,mid)],
             'downstream':w[(w.x>mid)&(w.x<=hi)],'outside probes':w[~w.x.between(lo,hi)]}
    rows = []
    for name,g in parts.items():
        rows.append(dict(region=name,frames=g.source_frame.nunique(),ids=g.track_id.nunique(),
                         samples=len(g),painted=g.measured_lane.notna().sum(),
                         in_previous_continuous=int(g.in_crossing_view.sum()),
                         in_previous_separate=int(g.other_piece_of_crossing_id.sum()),
                         other=int((~g.in_crossing_view & ~g.other_piece_of_crossing_id).sum())))
    report = pd.DataFrame(rows)
    report.to_csv(dest/'coverage.csv',index=False)
    print(report.to_string(index=False))
    print('Spanning the measured approach')
    print(runs[runs.spans_probes].to_string())


if __name__ == '__main__':
    main()
