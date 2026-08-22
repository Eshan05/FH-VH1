"""Independent image marks and per-ID lateral votes. Does not alter any labels."""
from pathlib import Path
from approach_views import np, pd, base, interp, PPM
from approach_paths import load, intervals
from approach_modes import faces, sample, BAND_GUARD
from approach_verify import border


def silhouettes(k):
    p = pd.read_csv(Path(__file__).with_name('approach_silhouettes.csv'))
    ev = pd.read_csv(base/'changes.csv')
    b = border()
    rows = []
    for r in p.itertuples():
        match = ev[ev.track_id.eq(r.track_id)&ev.start.le(r.frame)&ev.finish.ge(r.frame)]
        if len(match)!=1 or r.frame in k.source_frame.values:
            raise ValueError('Need a between-sample frame from the same episode')
        e = match.iloc[0]
        q = k[k.piece.eq(e.piece)&k.source_frame.between(e.start,e.finish)]
        ref = b['paint' if e.basis=='paint' else (e.link,q.map_part.iloc[0])]
        y = float(interp(ref,r.x))
        if not np.isfinite(y) or r.upper>=r.lower:
            raise ValueError('Invalid extent')
        before = r.frame<e.depart
        if not before and r.frame<=e.arrive:
            raise ValueError('Not a stable endpoint sample')
        label = e.before if before else e.after
        above = (q.direction.iloc[0]=='E')==(label=='outer')
        margin = y-r.lower if above else r.upper-y
        rows.append([r.track_id,r.frame,'before' if before else 'after',label,y,r.upper,r.lower,
                     margin,r.upper<y<r.lower,r.note])
    results = pd.DataFrame(rows,columns=('track_id frame phase expected stripe_y upper lower '
                                         'clearance_px straddles note').split())
    results.to_csv(base/'silhouettes.csv',index=False,float_format='%.3f')
    print(results.groupby(['track_id','phase']).agg(
          closest=('clearance_px','min'),furthest=('clearance_px','max'),overlap=('straddles','sum')).round(1))


def vote(k, stride, clip):
    # Look for support on different time intervals using one median per larger
    # tracked body. Neither the painted labels nor the predicted sides are inputs.
    k = k[k.class_name.isin(['car','van','bus','truck'])].copy()
    if 'piece' not in k:
        k['piece'] = k.track_id
    mode = pd.read_csv(base/'modes.csv').set_index('link')
    k = k.sort_values(['piece','source_frame'])
    rows = []
    for name,part,face in faces():
        g = k[k.link.eq(name)].copy()
        g['r'] = sample(g,face)
        width = np.median(np.abs(face.edge_y-face.median_y))
        sign = 1 if name.endswith('-E') else -1
        split = mode.loc[name,'split']
        for q in intervals(g[g.r.between(.05,.95)],stride,[]):
            advance = (q.x.iloc[-1]-q.x.iloc[0])*sign
            if advance<width*1.5 or len(q)<4:
                continue
            r = q.r.median()
            band = 'centre' if abs(r-split)<=BAND_GUARD else ('median' if r<split else 'outer')
            rows.append([clip,name,q.track_id.iloc[0],q.source_frame.iloc[0],q.source_frame.iloc[-1],
                         advance/PPM,r,band])
    d = pd.DataFrame(rows,columns='clip link track_id first last advance_m fraction position'.split())
    return d.sort_values('advance_m',ascending=False).drop_duplicates(['link','track_id'])


def main():
    k,stride = load()
    silhouettes(k)
    earlier = pd.read_csv(base/'earlier-riders.csv')
    votes = pd.concat([vote(k,stride,'replay'),vote(earlier,stride,'earlier')],ignore_index=True)
    print(pd.crosstab([votes['clip'],votes.link],votes.position))
    votes.to_csv(base/'held-tracks.csv',index=False,float_format='%.5f')
    marks = pd.read_csv(base/'verify-marks.csv')
    q = marks.pivot(index='track_id',columns='col',values='offset_px')
    s = pd.read_csv(base/'verify-flows.csv').set_index('track_id')
    if not q.index.equals(s.sort_index().index):
        raise ValueError('Mismatch between image and flow audits')
    if not ((q[0]*s.before_px>0)&(q[2]*s.after_px>0)).all():
        raise ValueError('Endpoint contradicts observation')
    print('Image check',len(q),'transitions, maximum central distance',q[1].abs().max())
    print('Supported flow',s.supported.sum(),'of',s.steps.sum(),'with patches',s.matched.sum())


if __name__=='__main__':
    main()
