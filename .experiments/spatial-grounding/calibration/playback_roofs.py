"""Independent checks for alternating points on a previously reviewed footprint."""
import sys
from playback_checks import src, dest, cv2, np, pd, stride, positions, select, matrices, transform, clips
from continuity_source import primary, images
from approach_views import PPM, W, H, base
from approach_verify import continue_flow, displacement
from junction_motion import flow_points


def review():
    table = positions()
    shown = select(table,'map')
    pairs = pd.read_csv(src.parent/'reviewed'/'footprints.csv')
    protected = set(table.loc[table.outcome.notna()|table.movement.notna(),'track_id'])
    switches = []
    for p in pairs.itertuples():
        tags = [p.keep,p.alternate]
        if p.clip!=primary or p.farthest<=PPM or protected.intersection(tags):
            continue
        t = shown[shown.track_id.isin(tags)].sort_values('source_frame')
        if t.source_frame.duplicated().any():
            continue
        for a,b in zip(t.itertuples(),t.iloc[1:].itertuples()):
            if (a.track_id!=b.track_id and b.source_frame-a.source_frame==stride
                and p.first<=b.source_frame<=p.last and a.class_name==b.class_name==p.kind):
                switches.append((b.source_frame,a.track_id,b.track_id))
    return shown,sorted(switches)


def examples():
    t,hops = review()
    t = t.set_index(['source_frame','track_id'])
    picks = []
    for i,(f,a,b) in enumerate(hops[::5]):
        # A fixed viewport across a pair; no superimposed detections.
        xa,ya = t.loc[(f-stride,a),['x','y']]
        xb,yb = t.loc[(f,b),['x','y']]
        left = round((xa+xb)/2)-190
        top = round((ya+yb)/2)-62
        for dt,tag in [(-stride,a),(0,b)]:
            picks.append((i+1,f+dt,tag,left,top))
    return pd.DataFrame(picks,columns=['pair','frame','track_id','left','top'])


def observations():
    shown,hops = review()
    tags = {v for _,a,b in hops for v in (a,b)}
    t = shown[shown.track_id.isin(tags)].copy()
    if t.empty:
        raise ValueError('No reviewed handoffs')
    return t.sort_values(['source_frame','track_id']),hops


def probe(a,b,xy,blocked):
    # Forward/backward Lucas-Kanade check. Sample the visible texture,
    # not points propagated from the other box.
    p = flow_points(a,*xy,3*PPM,PPM)
    if blocked is not None:
        x,y = np.rint(p[:,0]).astype(int).T
        p = p[~blocked[y,x]]
    q,ok = continue_flow(a,b,p)
    if blocked is not None:
        x,y = np.rint(q[:,0]).astype(int).T
        ok &= (x>=0)&(x<W)&(y>=0)&(y<H)
        ok[ok] &= ~blocked[y[ok],x[ok]]
    return displacement(p,q,ok)


def distributed(a,b,at,clip):
    # Split the inner horizontal extent of the projected detection into
    # five narrow patches. Do not let one high-texture obstruction outvote
    # the rest of the body by supplying most of the keypoints.
    m = clip.matrix(at.source_frame)
    boxes = clip.boxes(at.source_frame)
    boxes = boxes[np.isin(boxes[:,5],[2,4,5,6,7])]
    bad = (np.nan,np.nan,0)
    if not len(boxes):
        return bad
    err = np.linalg.norm(transform(m,(boxes[:,:2]+boxes[:,2:4])/2)-[at.x,at.y],axis=1)
    if min(err)>12:
        return bad
    x,y,u,v = boxes[err.argmin(),:4]
    polygon = transform(m,np.array([[x,y],[u,y],[u,v],[x,v]]))
    radius = min(int(np.ptp(polygon[:,0])*.07),int(.8*PPM))
    if radius<4:
        return bad
    votes = []
    for i in range(-2,3):
        pt = flow_points(a,at.x+i*(2*radius+1),at.y,radius,PPM)
        pt1,good = continue_flow(a,b,pt)
        dx,dy,n = displacement(pt,pt1,good)
        if n:
            votes.append((dx,dy))
    if len(votes)<3:
        return bad
    votes = np.array(votes)
    keep = np.linalg.norm(votes-np.median(votes,axis=0),axis=1)<1.5
    return (*np.median(votes[keep],axis=0),int(keep.sum())) if keep.sum()>=3 else bad


def flows(mode='flow'):
    target = dest/f'body-{mode}.csv'
    if target.exists():
        raise FileExistsError(target)
    t,hops = observations()
    times = {f:{r.track_id:r for r in z.itertuples()} for f,z in t.groupby('source_frame')}
    changes = {(f,b):a for f,a,b in hops}
    if len(changes)!=len(hops) or len({(f,a) for f,a,b in hops})!=len(hops):
        raise ValueError('Ambiguous alternates')
    mats = matrices()
    clip = next(clips('main'))
    blocked = None
    if mode=='masked':
        persistent = cv2.imread(str(base/'persistent-colour.png'),0)
        if persistent is None or persistent.shape!=(H,W):
            raise ValueError('Missing independent road survey mask')
        blocked = cv2.dilate(persistent,np.ones((13,13),np.uint8))>0
    prev = None
    rows = []
    for f,raw in images(times):
        now = cv2.cvtColor(cv2.warpPerspective(raw,mats[f],(W,H)),cv2.COLOR_BGR2GRAY)
        before = times.get(f-stride,{})
        for b,r in times[f].items():
            a = changes.get((f,b),b)
            if a not in before:
                continue
            u = before[a]
            if (a!=b and (b in before or a in times[f])) or (a==b and r.piece!=u.piece):
                raise ValueError('Conflicting footprint')
            if mode=='patches':
                dx,dy,na = distributed(prev,now,u,clip)
                rx,ry,nb = distributed(now,prev,r,clip)
            else:
                dx,dy,na = probe(prev,now,(u.x,u.y),blocked)
                rx,ry,nb = probe(now,prev,(r.x,r.y),blocked)
            residual = np.hypot(dx+rx,dy+ry)
            rows.append((f,a,b,u.x,u.y,r.x,r.y,dx,dy,na,nb,residual,
                         np.isfinite(residual) and residual<=2.))
        prev = now
    q = pd.DataFrame(rows,columns='frame a b x0 y0 x1 y1 dx dy n0 n1 cycle accepted'.split())
    q.to_csv(target,index=False,mode='x')
    print(q.groupby([q.a.ne(q.b).rename('switch'),'accepted']).size().to_string())
    print(q[~q.accepted].head(12).round(2).to_string(index=False))


def challenge():
    q = pd.read_csv(dest/'body-flow.csv')
    failed = q[~q.accepted]
    nearby = {f+dt for f in failed.frame for dt in [-stride,0,stride]}
    q = q[q.frame.isin(nearby)]
    rows = []
    for i,s in enumerate(q.itertuples(),1):
        left = round((s.x0+s.x1)/2)-190
        top = round((s.y0+s.y1)/2)-62
        rows.extend([(i,s.frame-stride,s.a,left,top),(i,s.frame,s.b,left,top)])
    return pd.DataFrame(rows,columns=['pair','frame','track_id','left','top'])


def sheet(nearby=False):
    probes = challenge() if nearby else examples()
    mats = matrices()
    fset = {f:cv2.warpPerspective(raw,mats[f],(W,H)) for f,raw in images(probes.frame)}
    grid = []
    for r in probes.itertuples():
        img = fset[r.frame][r.top:r.top+124,r.left:r.left+380].copy()
        scale = np.full((26,380,3),28,np.uint8)
        for x in range(0,380,10):
            cv2.line(scale,(x,0),(x,7 if x%50==0 else 4),(180,180,180),1)
            if x%50==0:
                cv2.putText(scale,str(x),(max(0,x-10),21),0,.42,(224,224,224),1,16)
        cv2.putText(img,f'{r.pair}: {r.frame}',(5,16),0,.43,(0,0,0),3,16)
        cv2.putText(img,f'{r.pair}: {r.frame}',(5,16),0,.43,(240,240,240),1,16)
        grid.append(np.vstack([img,scale]))
    path = dest/('body-challenge.png' if nearby else 'bodies.png')
    if path.exists():
        raise FileExistsError(path)
    sheet = np.vstack([np.hstack(grid[i:i+2]) for i in range(0,len(grid),2)])
    if not cv2.imwrite(str(path),sheet):
        raise IOError(path)
    print(len(grid)//2,'selected pairs')


if __name__=='__main__':
    cv2.setNumThreads(2)
    mode = sys.argv[1]
    if mode in ('sheet','challenge'):
        sheet(mode=='challenge')
    elif mode in ('flow','patches','masked'):
        flows(mode)
    else:
        raise ValueError(mode)
