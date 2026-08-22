"""Secondary observations, not lane assignments, new persistent IDs or filled gaps."""
from pathlib import Path
import sys
from approach_views import (np, pd, cv2, base, S, T, W, H, images, matrices,
                            stabilization, sheet, PULSE, REPLAY)
from approach_modes import faces, sample, EDGE
from approach_paths import load, intervals
from approach_assign import directed, assign, paint_link
from approach_audit import compare, TOL
from approach_hold import PREVIOUS, FRESH

TEST = Path(__file__).with_name('approach_test.csv')


def choose():
    seen = set(pd.read_csv(PREVIOUS).source_frame) | set(pd.read_csv(FRESH).source_frame)
    requested = []
    for clip,indices in [(PULSE,[12,29,37]),(REPLAY,[5,41,86,133])]:
        frames = sorted(pd.read_csv(clip).source_frame.unique())
        requested.extend(frames[i] for i in indices)
    if seen.intersection(requested):
        raise ValueError('Use different images for the final check')
    return requested


def supplemental(early, stride, proposals=None):
    # Visible, moving proposals not represented by an existing observation.
    # Reject potentially shared or duplicate matches before testing continuity.
    if proposals is None:
        proposals = pd.read_csv(base/'potential-bodies.csv')
    q = proposals[proposals.forward].copy()
    q['piece'] = q.track_id
    q['clear'] = False
    for f,g in q.groupby('source_frame'):
        found = early.loc[early.source_frame.eq(f),['x','y']].values
        pts = g[['x','y']].values
        n = np.linalg.norm(pts[:,None]-found[None,:],axis=2)
        between = np.linalg.norm(pts[:,None]-pts[None,:],axis=2)
        np.fill_diagonal(between,np.inf)
        q.loc[g.index,'clear'] = (n>2*TOL).all(axis=1) & (between>2*TOL).all(axis=1)
    extra = []
    for name,part,p in faces():
        width = np.median(np.abs(p.edge_y-p.median_y))
        sign = 1 if name.endswith('-E') else -1
        region = q.link.eq(name) & q.clear & q.x.between(p.x.min(),p.x.max())
        for g in intervals(q[region],stride,[]):
            if directed(g,sign,width):
                extra.append(g)
    if not extra:
        return pd.DataFrame()
    t = pd.concat(extra,ignore_index=True)
    t['segment'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
    # This namespace is explicitly local to the supplemental layer.
    if early.track_id.max()>=20000:
        raise ValueError('Candidate namespace collision')
    t['track_id'] = 20000+t.segment
    return assign(t,paint_link(pd.read_csv(REPLAY)))


def fringe(k,stride):
    # Keep the primary layer unchanged. An outer-side observation can be
    # supported without asserting the body is inside a lane or even on asphalt.
    k = k.copy()
    k['fringe'] = ''
    for name,part,p in faces():
        zone = k[k.link.eq(name)&k.map_part.eq(part)&k.basis.isin(['geometry','streams'])]
        if zone.empty:
            continue
        a,b = sample(zone,p),sample(zone,p,'unmasked_y')
        # Both estimates must place the centre near the outer edge or on
        # the outer side. Never expand either estimate by more than its guard.
        both = a.between(.5+EDGE,1+EDGE) & b.between(.5+EDGE,1+EDGE)
        clear = zone.side.eq('outer') | zone.reason.eq('road edge')
        width = np.median(np.abs(p.edge_y-p.median_y))
        for g in intervals(zone[clear&both],stride,[]):
            if not directed(g,1 if name.endswith('-E') else -1,width):
                continue
            ok = g.reason.eq('road edge') & g.side.isna()
            k.loc[g[ok].index,'fringe'] = 'outer'
    return k


def report():
    k,stride = load()
    early = pd.read_csv(base/'earlier-riders.csv')
    q = supplemental(early,stride)
    q.to_csv(base/'supplement.csv',index=False,float_format='%.6f')
    enriched = pd.concat([early,q],ignore_index=True)
    k = fringe(k,stride)
    f = k[k.fringe.ne('')]
    f[['source_frame','track_id','piece','link','class_name','u','fringe','lon','lat']].to_csv(
        base/'fringe.csv',index=False,float_format='%.8f')
    print('Edge observations:',len(f),'across',f.track_id.nunique(),'IDs')
    print('Separate moving candidates:',len(q),'across',q.track_id.nunique(),'short pieces')
    backed = k.copy()
    backed['side'] = backed.side.fillna(backed.fringe)
    runs = {'main':k,'edge evidence':backed,'early':early,'extra evidence':enriched}
    rows,checks = [],[]
    for phase,file in [('first',PREVIOUS),('fresh',FRESH),('test',TEST)]:
        if not file.exists():
            continue
        m = pd.read_csv(file)
        if phase=='test' and set(m.source_frame)!=set(choose()):
            raise ValueError('Check image list')
        m['y'] = m.sheet_y-36
        m['label_id'] = m.index+1
        for name,g in runs.items():
            obs = compare(m[m.source_frame.isin(g.source_frame)],g,name)
            obs['phase'] = phase
            checks.append(obs)
            methods = ['side_hint','side'] if name=='main' else ['side']
            for method in methods:
                col = method+'_result'
                valid = obs[obs.mark.isin(['m','o'])]
                tab = valid[col].value_counts()
                rows.append([phase,name,method,len(valid),*[tab.get(v,0) for v in
                    ['agree','withheld','missing','opposite','wrong link']],
                    obs[col].eq('ambiguous pick').sum(),obs[col].eq('parked pick').sum()])
    df = pd.DataFrame(rows,columns=('phase layer method clear agree withheld missing opposite '
                                     'wrong_link on_ambiguous on_parked').split())
    print(df.iloc[:,:9].to_string(index=False))
    df.to_csv(base/'context-check.csv',index=False)
    pd.concat(checks,ignore_index=True).to_csv(base/'context-inspection.csv',index=False,float_format='%.4f')


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--panels' in sys.argv:
        mats = {**matrices(),**stabilization()}
        for stamp,image in images(choose()):
            sheet(cv2.warpPerspective(image,S@T@mats[stamp],(W,H)),stamp)
            print(stamp, flush=True)
    else:
        report()
