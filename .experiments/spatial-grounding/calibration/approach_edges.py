"""Search for sustained changes in the pavement, separately from bright paint."""
from approach_views import (cv2, np, pd, base, links, interp, save, WINDOWS, PPM, FIND, FPS)
from road_draw import line, LIGHT, GOLD, LANES


def width_prior():
    return np.median([np.median(np.abs((b-a)[:,1])) for _,a,b in links()])


def parked(k):
    """Static large boxes repeatedly obscuring the pavement are not curb edges."""
    q = k[(k.confidence>=.5) & (k.kind!='motorcycle')].copy()
    xy = q[['x','y']].to_numpy()
    remaining = np.ones(len(q),bool)
    tol = .18*q.length.median()
    blocks = []
    for i,pt in enumerate(xy):
        if not remaining[i]:
            continue
        near = (((xy-pt)**2).sum(axis=1) < tol**2) & remaining
        if near.sum() < len(FIND)/3:
            continue
        obs = q[near]
        if obs.source_frame.nunique()<len(FIND)/3:
            continue
        ts = obs.source_frame/FPS
        if sum(ts.between(a-.1,b).any() for a,b in WINDOWS) < 3:
            continue
        blocks.append([*obs[['x','y','length','width']].median(), obs.source_frame.nunique()])
        remaining &= ~near
    return pd.DataFrame(blocks,columns='x y length width frames'.split())


def obstruction(shape, objects):
    mask = np.zeros(shape,np.uint8)
    for r in objects.itertuples():
        d = np.array([r.length,r.width])*.55
        pt = np.array([r.x,r.y])
        cv2.rectangle(mask,np.int32(pt-d),np.int32(pt+d),1,-1)
    return mask


def profile(gray, a, sign, ctr, width, blocked):
    # Offset from a common road centre, not from a learned traffic mode.
    x = np.arange(ctr-width//5, ctr+width//5+1)
    d = np.arange(-width//2, 2*width)
    y = np.rint(interp(a,x)[None,:] + sign*d[:,None]).astype(int)
    mid = (y>1) & (y<len(gray)-2)
    y = np.clip(y, 1, len(gray)-2)
    p = gray[y,x]
    dy = np.abs(gray[y-1,x]-gray[y+1,x])
    dx = np.abs(gray[y,x-1]-gray[y,x+1])
    texture = np.median(np.log1p(dx+dy),axis=1)
    edge = np.median(np.log1p(dy),axis=1)
    window = max(round(width * .085), 3)
    side = np.convolve(texture, np.full(window,1/window), mode='same')
    reach = window//2+2
    diff = np.roll(side, -reach) - np.roll(side, reach)
    # A clipped or black wedge is not a curb. Demand a visible patch on both sides.
    good = (mid & (p>5)).mean(axis=1) > .75
    seen = good & np.roll(good, -window) & np.roll(good, window)
    # Strong single rows are bounded so a parked car cannot win the entire road edge.
    ridge = np.clip(edge - 1.2, 0, 1.8)
    clear = blocked[y,x].mean(axis=1)<.2
    usable = clear & np.roll(clear, window//2) & np.roll(clear,-(window//2))
    return (d, np.where(seen & usable, -1.55*diff + .65*ridge, 0.),
            np.where(seen & usable, diff + ridge, 0.), seen, usable)


def trace(scores, step, scale):
    """Bound slope, and penalize jumps, not a fixed image location."""
    d = np.abs(np.subtract.outer(np.arange(scores.shape[1]), np.arange(scores.shape[1])))
    cost = np.where(d <= np.ceil(step*.14), scale*(d/step)**2, np.inf)
    parents = []
    best = scores[0].copy()
    for row in scores[1:]:
        options = best[:,None]-cost
        parents.append(np.argmax(options,axis=0))
        best = row+np.max(options,axis=0)
    path = [int(np.argmax(best))]
    for p in parents[::-1]:
        path.append(int(p[path[-1]]))
    return np.array(path[::-1])


def bounds(gray, a, b, blocked):
    width = round(width_prior())
    step = round(width*.36)
    sign = np.sign(np.median((b-a)[:,1]))
    x = np.arange(int(a[:,0].min())+width//5+1, int(a[:,0].max())-width//5, step)
    profiles = [profile(gray,a,sign,i,width,blocked) for i in x]
    d = profiles[0][0]
    score_in, score_out, visible, clear = (np.stack([row[i] for row in profiles]) for i in (1,2,3,4))
    rows = np.arange(len(x))
    near = np.where((d >= -.12*width)&(d <= .30*width))[0]
    inside = near[trace(score_in[:,near],step,40)]
    # Mid-carriageway seams and the far side of a parking strip are not the
    # first outside transition. Search for a consistent edge across sections.
    span = np.arange(round(.65*width),round(1.12*width)+1)
    ids = inside[:,None] + span
    score = score_out[rows[:,None],ids]
    cost = .20*((span/width-.88)/.2)**2
    outside = inside + span[trace(score-cost,step,50)]
    valid = visible[rows,inside] & visible[rows,outside]
    dev = np.where(valid,score_out[rows,outside],np.nan)
    origin = interp(a,x)
    return pd.DataFrame(dict(x=x, median_y=origin+sign*d[inside], edge_y=origin+sign*d[outside],
                             divider_score=score_in[rows,inside],outside_score=dev,visible=valid,
                             clear=clear[rows,inside]&clear[rows,outside]))


def paint(views, section):
    # Require strong two-sided contrast in different windows and connected dashes;
    # dashed paint is much more specific than a continuous paving or power line.
    def bright(g):
        return (g > 140) & ((g-np.maximum(np.roll(g,4,axis=0),np.roll(g,-4,axis=0)))>16)
    stable = np.sum([bright(g) for g in views],axis=0) >= len(views)//2+1
    mask = cv2.morphologyEx(stable.astype('uint8'),cv2.MORPH_CLOSE,np.ones((1,6),'uint8'))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    start, stop = section.x.min(), section.x.max()
    anchors = []
    for x,y,w,h,n in stats:
        s,t = x+w/2,y+h/2
        if w<PPM or w>5*PPM or w<3*h or n<w or not start<s<stop:
            continue
        inner, outer = (np.interp(s,section.x,v) for v in (section.median_y,section.edge_y))
        r = (t-inner)/(outer-inner)
        if .30<r<.70:
            anchors.append([x,y,w,h,s,t,r])
    pts = pd.DataFrame(anchors,columns='x y w h s t fraction'.split())
    # A credible transverse location has to recur longitudinally on that link.
    if len(pts):
        pts['aligned'] = (pts.fraction-pts.fraction.median()).abs()<=.065
        ok = pts[pts.aligned]
        span = (ok.s.max()-ok.s.min())/(stop-start)
        accepted = len(ok)>=4 and span>=.4
    else:
        pts['aligned'] = False
        span, accepted = 0., False
    return pts, span, accepted


def main():
    gray = cv2.imread(str(base/'surface.png'),0).astype('float32')
    objects = parked(pd.read_csv(base/'occupancy.csv'))
    objects.to_csv(base/'obstacles.csv',index=False,float_format='%.2f')
    blocked = obstruction(gray.shape,objects)
    views = [cv2.imread(str(base/f'window-{t}.png'),0).astype('float32') for t,_ in WINDOWS]
    smooth = cv2.GaussianBlur(gray,(31,1),0)
    detail = smooth-cv2.GaussianBlur(smooth,(1,25),0)
    save(base/'detail.png',np.clip(128+detail*12,0,255).astype('uint8'))
    im = cv2.cvtColor(gray.astype('uint8'),cv2.COLOR_GRAY2BGR)
    all_faces, all_pts, summary = [], [], []
    for key,a,b in links():
        p = bounds(gray,a,b,blocked)
        p['unmasked_y'] = bounds(gray,a,b,np.zeros_like(blocked)).edge_y
        trial = np.stack([bounds(v,a,b,blocked)[['median_y','edge_y']] for v in views])
        ref = p[['median_y','edge_y']].values
        err = np.abs(trial-ref)
        p['consistent'] = (err.max(axis=2) <= .06*width_prior()).sum(axis=0)
        p['outside_mad'] = np.median(err[:,:,1],axis=0)
        good = (p.visible & p.clear & (p.consistent>=4)
                & (p.divider_score>=1.) & (p.outside_score>=.8))
        p['observed'] = good
        # Allow only short, bracketed gaps in the map edges. Never extend a
        # polygon past the first or last reliable cross-section.
        left = p.x.where(good).ffill()
        right = p.x.where(good).bfill()
        p['covered'] = p.visible & (right-left <= 1.8*width_prior())
        for field in ['median_y','edge_y']:
            p[field] = p[field].where(good).interpolate(limit_area='inside').where(p.covered, p[field])
        p['segment'] = (p.covered & ~p.covered.shift(fill_value=False)).cumsum().where(p.covered,0)
        p['link'] = key
        all_faces.append(p)
        for y in [p.median_y,p.edge_y]:
            points = np.int32(np.round(np.column_stack([p.x,y])))
            for j in range(1,len(p)):
                if p.covered[j] and p.covered[j-1]:
                    shade = LANES['median'] if good[j] and good[j-1] else LIGHT
                    line(im,points[j-1:j+1],shade,1,False)
        pts, span, accepted = paint(views,p[p.visible])
        pts['link'] = key
        all_pts.append(pts)
        print(key,'median/extents',round(p.divider_score.median(),2),round(p.outside_score.median(),2),
              len(pts),'ridges,',pts.aligned.sum(),'aligned spanned',round(span,2),accepted)
        print(p[['x','median_y','edge_y','outside_score']].iloc[::3].to_numpy().round(1).tolist())
        for r in pts.itertuples():
            cv2.rectangle(im,(r.x-2,r.y-3),(r.x+r.w+2,r.y+r.h+3),GOLD if r.aligned else LIGHT,1,16)
        summary.append([key,len(pts),pts.aligned.sum(),span,accepted])
    pd.concat(all_faces).to_csv(base/'surface-probes.csv',index=False,float_format='%.4f')
    pd.concat(all_pts).to_csv(base/'ridges.csv',index=False,float_format='%.4f')
    pd.DataFrame(summary,columns='link candidates aligned span supported'.split()).to_csv(
        base/'paint.csv',index=False,float_format='%.4f')
    save(base/'surface-probes.jpg',im)


if __name__=='__main__':
    cv2.setNumThreads(2)
    main()
