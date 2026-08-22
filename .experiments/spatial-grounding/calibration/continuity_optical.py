"""Test flow-only estimates independently of rescued boxes, with two endpoint patches."""
from collections import defaultdict
from continuity_source import clips, out, cv2, np, pd, window, images
from continuity_pixels import witness, R, SIDE
from continuity_gaps import read, LIMIT, score

trial = out/'optical'


def inspect(folder,limit=LIMIT):
    suffix = '' if limit==LIMIT else f'-{limit}'
    d = pd.read_csv(folder/f'retile{suffix}-decisions.csv')
    t = d[(d.delta<=limit/2)&(d.na>=4)&(d.nb>=4)].copy()
    t['cx'],t['cy'] = (t.ax+t.bx)/2,(t.ay+t.by)/2
    crops = defaultdict(list)
    for z in t.itertuples():
        crops[z.first].append((z.Index,0,z.x0,z.y0))
        crops[z.source_frame].append((z.Index,1,z.cx,z.cy))
        crops[z.last].append((z.Index,2,z.x1,z.y1))
    observed = {f:p for c in clips() for f,p in read(c).groupby('source_frame')}
    matrices = {f:c.matrix(f) for c in clips() for f in c.frames}
    views = {}
    for f,raw in images(crops):
        for index,order,x,y in crops[f]:
            views[index,order] = cv2.warpPerspective(raw,window(x-R,y-R)@matrices[f],(SIDE,SIDE))
    results = []
    for z in t.itertuples():
        at = observed[z.source_frame]
        near = at[at.track_id.ne(z.track_id)]
        clearance = np.hypot(near.x-z.cx,near.y-z.cy).min()
        err = np.nan
        if z.sample=='hidden':
            gt = at[at.track_id.eq(z.track_id)].iloc[0]
            err = np.hypot(gt.x-z.cx,gt.y-z.cy)
        a,p,b = [views[z.Index,i] for i in range(3)]
        radius = 12 if z.vehicle=='motorcycle' else 20
        left,u = witness(a,p,radius)
        right,v = witness(b,p,radius)
        results.append(dict(row=z.Index,left=left,right=right,clearance=clearance,err=err,
                            verified=u and v and clearance>limit*2))
    scores = pd.DataFrame(results).set_index('row')
    d = d.join(t[['cx','cy']]).join(scores)
    d['verified'] = d.verified.eq(True)
    for _,g in d[d.trial.eq('actual') & d['sample'].eq('gap')].groupby('source_frame'):
        # Do not use an optical estimate next to another proposed recovery.
        xy = g[['cx','cy']].to_numpy()
        alt = g[['x','y']].to_numpy()
        candidates = np.where(g['pass'].to_numpy()[:,None],alt,xy)
        distance = np.linalg.norm(xy[:,None]-candidates[None,:],axis=2)
        np.fill_diagonal(distance,np.inf)
        d.loc[g.index[(distance<=2*limit).any(axis=1)],'verified'] = False
    d.to_csv(trial/f'{folder.name}{suffix}.csv',index=False)
    print(folder.name,d.groupby(['sample','trial']).verified.agg(['sum','size']))
    print(d[d.verified].groupby(['sample','trial']).err.agg(['median','max']))
    print(d[d.verified&~d['pass']&d['sample'].eq('gap')][[
        'clip','track_id','source_frame','cx','cy','left','right','delta']].round(2).to_string(index=False))


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    for folder in [out/'gaps',out/'bridge']:
        if not (trial/f'{folder.name}.csv').exists():
            inspect(folder)
        # The prior junction trial defaults to 8 px/16 px separation;
        # keep that result. Also run the protocol's 12 px/24 px separation.
        for kind in ['cache','retile']:
            if not (folder/f'{kind}-12-decisions.csv').exists():
                score(pd.read_csv(folder/'cases.csv'),kind=='retile',folder,12)
        if not (trial/f'{folder.name}-12.csv').exists():
            inspect(folder,12)
