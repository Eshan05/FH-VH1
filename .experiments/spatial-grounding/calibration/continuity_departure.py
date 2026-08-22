"""Separate stopped identity checks from camera-boundary detection recovery."""
from continuity_dwell import (trial as first,examine,pd,np,clips,cv2,out,PPM,
                              exclusive)

trial = out/'departure'


def stress(t,c,boxes):
    old = pd.read_csv(first/f'tests-{c.name}.csv')
    data = old.loc[:, 'clip':'separation']
    rows = data.to_dict('records')
    known = set(zip(old.a,old.b,old.end,old.start))
    paths = {i:(q.source_frame.values,q[['x','y']].values) for i,q in t.groupby('track_id')}
    at = dict(tuple(t.groupby('source_frame')))
    def travelled(tag,when,xy,before):
        f,p = paths[tag]
        positions = p[f<=when] if before else p[f>=when]
        return np.linalg.norm(positions-xy,axis=1).max(initial=0.)>=2*PPM
    for r in rows:
        r['arrived'] = travelled(r['a'],r['end'],[r['x0'],r['y0']],True)
        r['departed'] = r['kind']!='tail' and travelled(r['b'],r['start'],[r['x1'],r['y1']],False)
        yield r
        if r['kind']=='swap':
            continue
        frame = at[r['start']]
        pool = frame[(frame.rider==r['rider'])&~frame.track_id.isin([r['a'],r['b']])]
        order = np.hypot(pool.x-r['x1'],pool.y-r['y1']).sort_values()
        for p in pool.loc[order.index].itertuples():
            if not travelled(p.track_id,p.source_frame,[p.x,p.y],False):
                continue
            key = (r['a'],p.track_id,r['end'],p.source_frame)
            if key not in known:
                known.add(key)
                yield dict(r,b=p.track_id,kind='moving rival',x1=p.x,y1=p.y,departed=True,
                           separation=np.hypot(p.x-r['x0'],p.y-r['y0']))
            break


def audit():
    parts,detail = [],[]
    for c in clips():
        report,table = trial/f'tests-{c.name}.csv',trial/f'samples-{c.name}.csv'
        if not report.exists() or not table.exists():
            summary,points = examine(c,stress)
            points.to_csv(table,index=False)
            summary.to_csv(report,index=False)
        parts.append(pd.read_csv(report))
        detail.append(pd.read_csv(table))
    q = pd.concat(parts,ignore_index=True)
    p = pd.concat(detail,ignore_index=True)
    keys = ['clip','test']
    # Check the old trials actually ran; never improve by skipping a hard case.
    prior = pd.read_csv(first/'decisions.csv').sort_values(['clip','test'])
    cols = ['clip','kind','a','b','end','start','verified','whole']
    pd.testing.assert_frame_equal(prior[cols].reset_index(drop=True),
        q[~q.kind.eq('moving rival')].sort_values(keys)[cols].reset_index(drop=True))
    q['linked'] = (q.visual & q.arrived & q.departed & q.inliers.ge(4) &
                   q.separation.le(PPM) & q.worst.le(12) & q.residual.le(2) &
                   q.near.gt(12) & q.near.gt(q.worst+4))
    q['series'] = (q.verified & q.arrived & q.whole & q.near.gt(24) & q.worst.le(2) & q.gap.le(9))
    print(q.groupby('kind').agg(n=('a','size'),travel=('departed','sum'),linked=('linked','sum'),
                                series=('series','sum')))
    print(q[q.kind.isin(['restart','tail'])&q.visual][['clip','a','b','gap','near','worst','dx','dy',
                    'residual','linked','series']].round(2).to_string(index=False))
    wrong = q.kind.isin(['swap','moving rival'])
    print('Departing rivals inside radius:',(wrong&q.departed&q.arrived&q.separation.le(PPM)).sum())
    q['selected'] = False
    if q.loc[wrong,'linked'].any():
        print('Withholding all restarts')
    else:
        for _,g in q[q.linked&q.kind.eq('restart')].groupby('clip'):
            q.loc[exclusive(g).index,'selected'] = True
    if q.loc[wrong,'series'].any():
        print('Withholding all series')
    else:
        q.loc[q.series&q.kind.isin(['internal','tail']),'selected'] = True
    if q[q.selected&q.kind.isin(['restart','tail'])].duplicated(['clip','a']).any():
        raise ValueError('More than one successor')
    p.to_csv(trial/'samples.csv',index=False)
    q.to_csv(trial/'decisions.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    audit()
