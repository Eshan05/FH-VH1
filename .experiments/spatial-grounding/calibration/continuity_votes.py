"""Compare one orientation with corroboration. No use of manual landmarks in selection."""
from continuity_views import table, trial, clips, pd, np
from continuity_source import stride


def within(g,small):
    if small:
        return g[g.name=='motorcycle']
    return g[g.name.isin(['car','bus','truck','van','tricycle'])]


def choose(p,group,at,single=False):
    if min(p.na,p.nb)<4:
        return 'insufficient features',{}
    if np.hypot(p.ax-p.bx,p.ay-p.by)>12:
        return 'disagree',{}
    opts = within(group,p.vehicle=='motorcycle')
    if single:
        opts = opts[opts.view==0]
    opts = opts[(np.hypot(opts.x-p.ax,opts.y-p.ay)<=12)&(np.hypot(opts.x-p.bx,opts.y-p.by)<=12)]
    strong = opts[opts.score.ge(.35)]
    if not len(strong):
        return 'no strong detection',{}
    anchor = strong.loc[strong.score.idxmax()]
    dist = np.hypot(opts.x-anchor.x,opts.y-anchor.y)
    near = opts[(dist<=6)&opts.score.ge(.2)]
    data = dict(x=anchor.x,y=anchor.y,view=int(anchor['view']),box=int(anchor.box),
                name=anchor['name'],score=anchor.score,votes=near.view.nunique())
    if not single and data['votes']<2:
        return 'single view',data
    if (dist[opts.score.ge(.35)]>6).any():
        return 'conflicting detections',data
    others = at[at.track_id!=p.track_id]
    data['clearance'] = np.hypot(others.x-anchor.x,others.y-anchor.y).min()
    if not data['clearance']>24:
        return 'conflict',data
    if p.sample=='hidden':
        real = at[at.track_id==p.track_id].iloc[0]
        data['error'] = np.hypot(real.x-anchor.x,real.y-anchor.y)
    return 'supported',data


def score():
    v = pd.read_csv(trial/'detections.csv')
    crops = dict(tuple(v.groupby(['case','source_frame'])))
    t = pd.read_csv(trial/'cases.csv')
    motions = pd.read_csv(trial/'carry.csv').merge(t,on=['case','trial'],validate='many_to_one')
    if len(motions)!=t.missing.sum():
        raise ValueError('Incomplete optical tests')
    frames = {f:g for c in clips() for f,g in table(c).groupby('source_frame')}
    rows = []
    for single in [True,False]:
        for p in motions.itertuples():
            g = crops.get((p.case,p.source_frame),v.iloc[:0])
            reason,values = choose(p,g,frames[p.source_frame],single)
            rows.append(dict(mode='one' if single else 'vote',case=p.case,clip=p.clip,trial=p.trial,
                 sample=p.sample,track_id=p.track_id,source_frame=p.source_frame,reason=reason,**values))
    decisions = pd.DataFrame(rows)
    active = decisions[(decisions['sample']=='gap')&(decisions.trial=='actual')&(decisions.reason=='supported')]
    for _,p in active.groupby(['mode','source_frame']):
        xy = p[['x','y']].values
        conflict = (np.linalg.norm(xy[:,None]-xy[None,:],axis=2)<=24).sum(axis=1)>1
        decisions.loc[p.index[conflict],'reason'] = 'collision'
    decisions['accepted'] = decisions.reason=='supported'
    summary = decisions.groupby(['mode','sample','trial']).agg(samples=('case','size'),
                  added=('accepted','sum'),max_px=('error','max'),median_px=('error','median'))
    print(summary.round(2))
    print(pd.crosstab(decisions[decisions['sample'].eq('gap')&decisions.trial.eq('actual')].reason,decisions['mode']))
    voted = decisions[decisions['mode']=='vote']
    print(voted[voted.accepted&voted['sample'].eq('gap')].groupby('track_id').source_frame.agg(['size','min','max']))
    decisions.to_csv(trial/'decisions.csv',index=False)
    # No estimate after a termination. Just record support near the last
    # observed centre so that the operator can review visibility by frame.
    screen = []
    for z in pd.read_csv(trial/'tails.csv').itertuples():
        for f in range(z.first+stride,z.last,stride):
            g = within(crops.get((z.case,f),v.iloc[:0]),z.vehicle=='motorcycle')
            g = g[np.hypot(g.x-z.x0,g.y-z.y0)<=16]
            n = 0
            if len(g):
                peak = g.loc[g.score.idxmax()]
                n = g[np.hypot(g.x-peak.x,g.y-peak.y)<=6].view.nunique()
            screen.append(dict(case=z.case,source_frame=f,track_id=z.track_id,views=n,score=g.score.max(),
                               strong=n>=2 and g.score.max()>=.35))
    screen = pd.DataFrame(screen)
    print('Terminal screen:',len(screen),int(screen.strong.sum()))
    screen.to_csv(trial/'visibility.csv',index=False)


if __name__=='__main__':
    score()
