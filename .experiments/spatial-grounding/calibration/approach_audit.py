"""A geometry-only check is not an end-to-end observation. Keep both denominators."""
from pathlib import Path
from approach_views import np, pd, base, PPM, lanes, S, T, transform, interp, matrices, stabilization, out
from approach_assign import assign, paint_link
from approach_modes import faces, sample

TOL = PPM  # rectified image centre tolerance, not a world accuracy claim


def match(marks, tracks, limit=TOL):
    m = marks.copy()
    m['match'] = -1
    m['error_px'] = np.nan
    for f,g in marks.groupby('source_frame'):
        q = tracks[tracks.source_frame.eq(f)]
        if q.empty:
            continue
        d = np.linalg.norm(g[['x','y']].values[:,None]-q[['x','y']].values[None,:],axis=2)
        taken, used = set(),set()
        for pos in np.argsort(d,axis=None):
            i,j = np.unravel_index(pos,d.shape)
            if d[i,j]>limit:
                break
            if i not in taken and j not in used:
                m.loc[g.index[i],['match','error_px']] = [q.index[j],d[i,j]]
                taken.add(i)
                used.add(j)
    return m


def compare(marks, tracks, label, limit=TOL):
    m = match(marks,tracks,limit)
    r = tracks.reindex(m.match).reset_index(drop=True)
    m = m.reset_index(drop=True)
    m['set'] = label
    m['track_id'] = r.track_id.astype('Int64')
    m['why'] = r.reason.fillna('no observation')
    m['observed_link'] = r.link
    m['measured_u'] = r.u
    for field in ('geometric','occupancy','side','side_hint'):
        if field not in r:
            continue
        m[field] = r[field].fillna('').str.replace('-side','',regex=False)
        valid = m[field].isin(['median','outer'])
        m[field+'_result'] = np.select([
            m.match.eq(-1),~valid,r.link.ne(m.expected_link),m.mark.eq('?'),m.mark.eq('p'),
            m[field].str[0].eq(m.mark)],
            ['missing','withheld','wrong link','ambiguous pick','parked pick','agree'],'opposite')
    return m.drop(columns='match')


def stripe_check(confirmed):
    # Compare the lateral shapes to an independently fitted dashed split.
    mode = pd.read_csv(base/'modes.csv').set_index('link')
    stripe, = [transform(S,b) for lane,a,b in lanes() if lane=='median']
    rs = []
    for name,_,face in faces():
        if name!=confirmed:
            continue
        q = pd.DataFrame(stripe,columns=['x','y'])
        q['r'] = sample(q,face)
        w = interp(face[['x','edge_y']].values,q.x)-interp(face[['x','median_y']].values,q.x)
        for model, split in [('half',.5),('modes',mode.loc[name,'split'])]:
            q[model+'_px'] = (q.r-split)*w
        rs.append(q.dropna())
    result = pd.concat(rs)
    result.to_csv(base/'control-stripe.csv',index=False,float_format='%.5f')
    print('Control median error (px)',result[['half_px','modes_px']].abs().median().round(2).to_dict())


def old_marks(k):
    p = pd.read_csv(out.parent/'margin-flow/positions.csv')
    p = p[p.expected.isin(['median-side','outer-side'])].copy()
    p[['x','y']] = p[['x','y']].astype(float)
    mats = stabilization()
    for stamp,g in p.groupby('frame'):
        p.loc[g.index,['x','y']] = transform(S@T@mats[stamp],g[['x','y']]*3)
    p = p.rename(columns={'frame':'source_frame'})
    p = match(p,k)
    rows = k.reindex(p.match)
    p['new_side'] = rows.side.to_numpy()
    p['new_id'] = rows.track_id.to_numpy()
    p['new_link'] = rows.link.to_numpy()
    p['new_reason'] = rows.reason.to_numpy()
    p.to_csv(base/'earlier-review.csv',index=False,float_format='%.3f')


def trace_missing(result):
    # Detector proposals are not tracks and are never scored as matches.
    mats = matrices()
    misses = result[result['set'].eq('riders') & result.mark.isin(['o','m'])
                    & result.side_result.eq('missing')].copy()
    for r in misses.itertuples():
        f = r.source_frame
        d = np.load(base/f'pulse-inputs/{f}.npy')
        xy = transform(S@T@mats[f],(d[:,:2]+d[:,2:4])/2)
        delta = np.linalg.norm(xy-[r.x,r.y],axis=1)
        good = np.isin(d[:,5],[2,4,5,6,7]) & (delta<=TOL)
        if good.any():
            misses.loc[r.Index,'closest_px'] = delta[good].min()
            misses.loc[r.Index,'proposals'] = int(good.sum())
            misses.loc[r.Index,'peak_confidence'] = d[good,4].max()
    misses[['label_id','source_frame','x','y','expected_link','closest_px','proposals','peak_confidence']].to_csv(
        base/'missing-inputs.csv',index=False,float_format='%.3f')


def audit():
    marks = pd.read_csv(Path(__file__).with_name('approach_marks.csv'))
    marks['y'] = marks.sheet_y-36
    marks['label_id'] = marks.index+1
    k = pd.read_csv(base/'positions.csv',low_memory=False)
    e = pd.read_csv(base/'earlier.csv')
    riders = pd.read_csv(base/'earlier-riders.csv')
    confirmed = paint_link(k)
    stripe_check(confirmed)
    old_marks(k)
    sets = []
    for label,tracks in [('replay',k),('earlier',e),('riders',riders)]:
        g = marks[marks.source_frame.isin(tracks.source_frame)].copy()
        sets.append(compare(g,tracks,label))
    # Give the geometry just the pick location and the manually identified link.
    # This isolates dead bands, end caps and occlusion from missing detections.
    raw = marks[['x','y','source_frame','label_id','expected_link']].rename(
        columns={'label_id':'track_id','expected_link':'link'})
    sets.append(compare(marks,assign(raw,confirmed),'manual centre'))
    result = pd.concat(sets,ignore_index=True)
    trace_missing(result)
    result.to_csv(base/'inspection.csv',index=False,float_format='%.4f')
    rows = []
    for label,g in result[result.mark.isin(['m','o'])].groupby('set',sort=False):
        for method in ['side_hint','geometric','occupancy','side']:
            counts = g[method+'_result'].value_counts()
            if not counts.empty:
                rows.append([label, method, len(g),*[counts.get(s,0) for s in (
                    'agree','opposite','wrong link','withheld','missing')]])
    tab = pd.DataFrame(rows,columns='set method picks agree opposite wrong_link withheld missing'.split())
    tab.to_csv(base/'method-audit.csv',index=False)
    print(tab.to_string(index=False))
    print('Disputes:',result[result.side_result.isin(['wrong link','opposite','parked pick'])][
        ['label_id','set','source_frame','x','expected_link','track_id','mark','side','measured_u']].to_string(index=False)[:600])


if __name__=='__main__':
    audit()
