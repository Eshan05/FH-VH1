"""Optional visual anchors. Reports and trail identities stay on their own data."""
from playback_roofs import dest, images, review, examples, challenge, pd, np, cv2, stride, matrices
from playback_checks import FPS
from continuity_source import save
from approach_views import W,H


def link_runs(flow):
    # Carry only a local display reference through directly witnessed
    # handoffs. Stop even on a same-ID edge if either flow test failed.
    runs,ends = [],{}
    for e in flow[flow.accepted].sort_values('frame').itertuples():
        start = e.frame-stride,e.a
        key = e.frame,e.b
        chain = ends.pop(start,None)
        if chain is None:
            chain = [(start,np.zeros(2))]
            runs.append(chain)
        if key in ends:
            raise ValueError('Two sources for one visual point')
        chain.append((key,chain[-1][1]+[e.dx,e.dy]))
        ends[key] = chain
    return [run for run in runs if len({key[1] for key,_ in run})>1]


def anchors(flow,method,by_distance=False):
    table,changes = review()
    table = table.set_index(['source_frame','track_id'])
    allowed = set(changes)
    rows = []
    for run in link_runs(flow):
        keys,motion = zip(*run)
        t = table.loc[list(keys)]
        xy = t[['x','y']].values
        relative = xy-np.array(motion)
        # One of the actual observed points in body coordinates. No
        # averaging of boxes or use of the inspection marks.
        distances = np.linalg.norm(relative[:,None]-relative[None,:],axis=2)
        objective = {'minimax':distances.max,'medoid':distances.sum}[method]
        anchor = int(objective(axis=1).argmin())
        offset = np.tile(relative[anchor],(len(t),1))
        # Pin measured slow-group centres exactly. A fixed-duration ramp
        # can move backwards on a slow approach. With a distance ramp the
        # correction cannot outrun the vehicle (smoothstep slope <= 1.5).
        fixed = np.flatnonzero(t.queue)
        if len(fixed):
            if by_distance:
                arc = np.r_[0,np.linalg.norm(np.diff(motion,axis=0),axis=1).cumsum()]
                delta = abs(arc[:,None]-arc[fixed])
                nearest = abs(np.arange(len(t))[:,None]-fixed).argmin(axis=1)
                scale = 3*np.linalg.norm(relative[fixed[nearest]]-offset,axis=1)
                age = np.minimum(1.,delta[np.arange(len(t)),nearest]/np.maximum(1.,scale))
            else:
                delta = np.arange(len(t))[:,None]-fixed
                nearest = np.abs(delta).argmin(axis=1)
                age = np.minimum(1.,np.min(abs(delta),axis=1)*stride/FPS)
            w = (1.-age*age*(3.-2.*age))[:,None]
            offset += (relative[fixed[nearest]]-offset)*w
        target = np.asarray(motion)+offset
        target[fixed] = xy[fixed]
        for i,(frame,tag) in enumerate(keys):
            previous = keys[i-1][1] if i else tag
            handoff = previous!=tag
            if handoff and (frame,previous,tag) not in allowed:
                raise ValueError('Unverified handoff')
            if handoff and (t.queue.iat[i] or t.queue.iat[i-1]):
                raise ValueError('Do not use a display handoff at a queue measurement')
            rows.append((frame,tag,t.piece.iat[i],*xy[i],*target[i],handoff,previous,keys[anchor][0]))
    return pd.DataFrame(rows,columns='frame tag piece x y ax ay handoff previous reference'.split())


def errors(t):
    marks = []
    for group,crops,name in [('switches',examples(),'body-marks'),('sign',challenge(),'body-challenge-marks')]:
        m = crops.merge(pd.read_csv(dest/(name+'.csv')),on=['frame','pair'],validate='one_to_one')
        if len(m)!=len(crops):
            raise ValueError('Inspection marks do not match')
        m['body_x'] = m.left+(m.front_x+m.rear_x)/2
        m['group'] = group
        marks.append(m)
    v = pd.concat(marks).merge(t,left_on=['frame','track_id'],right_on=['frame','tag'],validate='many_to_one')
    if len(v)!=sum(map(len,marks)):
        raise ValueError('Missing check')
    parts = []
    for method in ['x','medoid','minimax']:
        check = v[['group','pair','frame','tag','body_x',method]].rename(columns={method:'marker_x'}).copy()
        check['method'] = method if method!='x' else 'measured'
        check['offset'] = check.marker_x-check.body_x
        check['step_error'] = check.groupby(['group','pair']).offset.diff()
        parts.append(check)
    return pd.concat(parts)


def distance_test():
    flow = pd.read_csv(dest/'body-masked.csv')
    first = pd.read_csv(dest/'anchors.csv')
    second = anchors(flow,'minimax',by_distance=True)
    # Do not use an anchor if we introduce a backwards step on either
    # side of the pinned region where optical motion went forwards.
    for name,g in [('time',first),('arc',second)]:
        print(name,'steps opposing scene motion')
        where = g.set_index(['frame','tag'])
        t,_ = review()
        pinned = set(zip(t.loc[t.queue,'source_frame'],t.loc[t.queue,'track_id']))
        opposing = []
        for r in flow.itertuples():
            a,b = (r.frame-stride,r.a),(r.frame,r.b)
            if a not in where.index or b not in where.index or (a in pinned and b in pinned):
                continue
            u,v = where.loc[[a,b],['ax','ay']].to_numpy()
            if (v-u)@[r.dx,r.dy]<0:
                opposing.append(r.frame)
        print(opposing)
        if name=='arc' and opposing:
            raise ValueError('Display reversal')
    mask = first.handoff|first.handoff.shift(-1,fill_value=False)
    np.testing.assert_allclose(first.loc[mask,['ax','ay']],second.loc[mask,['ax','ay']],atol=1.e-7)
    second.to_csv(dest/'anchor-arc.csv',index=False,mode='x')


def run():
    target = dest/'anchors.csv'
    report = dest/'anchor-checks.csv'
    view = dest/'body-check.jpg'
    if any(path.exists() for path in (target,report,view)):
        raise FileExistsError('Anchor experiment already recorded')
    primary = pd.read_csv(dest/'body-masked.csv')
    primary = primary.sort_values('frame')
    best = anchors(primary,'minimax')
    control = anchors(primary,'medoid')
    tab = best[['frame','tag','x']].assign(minimax=best.ax,medoid=control.ax)
    check = errors(tab)
    print(check.assign(step=check.step_error.abs(),loc_error=check.offset.abs())
          .groupby(['group','method'])[['loc_error','step']].agg(['count','median','mean','max']).round(2).to_string())
    print('Patches',len(best),'handoffs',best.handoff.sum(),'references',best.reference.unique())
    print('minimax vs measured maximum change:',np.hypot(best.ax-best.x,best.ay-best.y).max())
    sample = best.iloc[np.linspace(0,len(best)-1,16).round().astype(int)].set_index('frame')
    mats = matrices()
    tiles = []
    for f,raw in images(sample.index):
        x,y,ax,ay = sample.loc[f,['x','y','ax','ay']].round().astype(int)
        im = cv2.warpPerspective(raw,mats[f],(W,H))
        cv2.circle(im,(x,y),7,(30,40,230),2,16)
        cv2.circle(im,(ax,ay),7,(31,41,32),-1,16)
        cv2.circle(im,(ax,ay),5,(104,248,160),-1,16)
        tile = im[ay-51:ay+51,ax-155:ax+155]
        cv2.putText(tile,str(f),(5,15),0,.41,(30,30,30),3,16)
        cv2.putText(tile,str(f),(5,15),0,.41,(245,245,245),1,16)
        tiles.append(tile)
    save(view,np.vstack([np.hstack(tiles[n:n+4]) for n in range(0,len(tiles),4)]))
    best.to_csv(target,index=False,mode='x')
    check.to_csv(report,index=False,mode='x')


if __name__=='__main__':
    import sys
    cv2.setNumThreads(2)
    distance_test() if '--arc' in sys.argv else run()
