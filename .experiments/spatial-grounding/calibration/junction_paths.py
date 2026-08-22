"""Keep approach evidence and physical continuity distinct. Never span missing observations."""
from approach_paths import load, DWELL
from junction_views import base, out, dest, pd, np, FPS

# Label time is the nearest supported observation, not the time the track crossed a gate.
def original():
    k,stride = load()
    e = pd.read_csv(base/'gate-context.csv')
    fixed = pd.read_csv(out/'movements.csv')
    truth = fixed[fixed.model.eq('road') & fixed.counted]
    keys = ['track_id','path_id','origin','destination','entry_frame','exit_frame','movement']
    pd.testing.assert_frame_equal(e[keys],truth[keys].reset_index(drop=True))
    return k,stride,e


def legs(k, e, stride):
    """Walk away from a gate only as far as the same uninterrupted arm permits."""
    for event in e.itertuples():
        part = k[k.piece.eq(event.piece)]
        core = part[part.source_frame.between(event.entry_frame,event.exit_frame)]
        expected = np.arange(event.entry_frame,event.exit_frame+1,stride)
        if (not np.array_equal(core.source_frame.to_numpy(),expected)
                or not part.track_id.eq(event.track_id).all() or not part.path_id.eq(event.path_id).all()):
            raise ValueError('Missing samples or changed identity')
        for end,stamp,arm in [('in',event.entry_frame,event.origin),('out',event.exit_frame,event.destination)]:
            q = part[part.source_frame.le(stamp) if end=='in' else part.source_frame.ge(stamp)]
            q = q.sort_values('source_frame',ascending=end=='out')
            broken = q.link.ne(arm) | q.travel.ne(end) | q.source_frame.diff().abs().fillna(stride).ne(stride)
            q = q[broken.cumsum().eq(0)]
            if q.empty or q.source_frame.iloc[0]!=stamp:
                raise ValueError('Wrong gate')
            yield event,end,stamp,arm,q


def best(q,stride,side,group,seconds=DWELL):
    # Rows are in increasing distance in time from this gate, even inbound.
    n = 1 + int(np.ceil(seconds*FPS/stride))
    for _,p in q.groupby((q[side].ne(q[side].shift()) | q[group].ne(q[group].shift())
                          | q.source_frame.diff().abs().ne(stride)).cumsum()):
        if p[side].iloc[0] and len(p)>=n:
            return p.iloc[:n]


def summarize(df,method):
    pairs = df.pivot(index=['piece','entry_frame'],columns='end',values='age_s')
    t = pairs.notna()
    return dict(method=method,events=len(pairs),inbound=t['in'].sum(),outbound=t.out.sum(),
                both=t.all(axis=1).sum(),neither=(~t).all(axis=1).sum(),
                at_gates=pairs.eq(0).all(axis=1).sum(),recent=pairs.le(1).all(axis=1).sum())


def audit():
    k,stride,e = original()
    fringe = pd.read_csv(base/'fringe.csv')
    idx = ['track_id','source_frame','piece','link']
    k['edge'] = np.where(pd.MultiIndex.from_frame(k[idx]).isin(pd.MultiIndex.from_frame(fringe[idx])),
                         'outer','')
    k['fringe_part'] = k.map_part
    records = []
    for ev,end,f,arm,g in legs(k,e,stride):
        for name,span in [('primary',DWELL),('one sample',0),('with prior fringe',DWELL)]:
            p = best(g,stride,'where','map_part',span)
            basis = 'primary'
            if name=='with prior fringe' and p is None:
                p = best(g,stride,'edge','fringe_part')
                basis = 'fringe'
            stamp = None if p is None else int(p.source_frame.iloc[0])
            age = (abs(stamp-f)/FPS) if stamp is not None else None
            label = '' if p is None else p['where' if basis=='primary' else 'edge'].iloc[0]
            if name=='primary':
                prev = getattr(ev,end+'_label')
                prev_stamp = getattr(ev,end+'_stamp')
                if (label!=(prev if pd.notna(prev) else '') or
                        stamp!=(int(prev_stamp) if pd.notna(prev_stamp) else None)):
                    raise ValueError('Prior approach evidence did not reproduce')
            records.append(dict(method=name,piece=ev.piece,track_id=ev.track_id,path_id=ev.path_id,
                                entry_frame=ev.entry_frame,end=end,link=arm,gate=f,
                                samples=len(g),source_labels=g['where'].ne('').sum(),
                                source_basis=getattr(ev,end+'_basis'),
                                reason=g.reason.value_counts().index[0],label=label,
                                stamp=stamp,age_s=age))
    d = pd.DataFrame(records)
    d['stamp'] = d.stamp.astype('Int64')
    d.to_csv(dest/'audit.csv',index=False,float_format='%.5f')
    results = pd.DataFrame([summarize(g,n) for n,g in d.groupby('method',sort=False)])
    results.to_csv(dest/'controls.csv',index=False)
    print(results.to_string(index=False))
    gaps = d[d.method.eq('primary')&d.label.eq('')]
    print(gaps.groupby(['link','reason']).size())


if __name__=='__main__':
    audit()
