"""Recheck transitions on source frames, not smoothed tracker positions."""
from collections import defaultdict
from approach_views import (np, pd, cv2, S, T, W, H, base, save, images, stabilization,
                            lanes, interp, transform, BG, titles, text, INK, FPS)
from approach_modes import faces
from approach_paths import load, DWELL
from road_draw import GOLD, LIGHT


def border():
    d = pd.read_csv(base/'modes.csv').set_index('link')
    lines = {}
    for name,_,c in lanes():
        if name=='median':
            lines['paint'] = transform(S,c)
    for key,part,p in faces():
        r = d.loc[key,'split'] if d.loc[key,'supported'] else .5
        lines[key,part] = np.column_stack([p.x,p.median_y+r*(p.edge_y-p.median_y)])
    for key,p in pd.read_csv(base/'cap.csv').groupby(['link','part']):
        lines[key] = p[['x','split']].values
    return lines


def offset(line, x, y, direction):
    # Positive towards the roadside, regardless of direction.
    return (y-interp(line,x))*(-1 if direction=='E' else 1)


def features(frame, r):
    w,h = (10,6) if r.class_name=='motorcycle' else (21,10)
    x,y = int(round(r.x)),int(round(r.y))
    if x-w<0 or y-h<0:
        return np.empty((0,1,2),np.float32)
    p = cv2.goodFeaturesToTrack(frame[y-h:y+h+1,x-w:x+w+1], maxCorners=32,
                                 qualityLevel=.01,minDistance=2,blockSize=3)
    if p is None:
        return np.empty((0,1,2),np.float32)
    return p + np.float32([x-w,y-h])


def continue_flow(a, b, points):
    if not len(points):
        return points, np.zeros(0,bool)
    options = dict(winSize=(13,13),maxLevel=2)
    q,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,points,None,**options)
    reverse,back,_ = cv2.calcOpticalFlowPyrLK(b,a,q,None,**options)
    good = (ok.ravel()>0) & (back.ravel()>0) & (np.linalg.norm(reverse-points,axis=2).ravel()<1.)
    return q,good


def displacement(src,dst,good):
    v = (dst-src).reshape(-1,2)[good]
    if len(v)>=4:
        mask = np.linalg.norm(v-np.median(v,axis=0),axis=1)<=1.5
        if mask.sum()>=4 and mask.mean()>.5:
            return [*np.median(v[mask],axis=0),int(mask.sum())]
    return [np.nan,np.nan,0]


def patch_motion(a,b,r):
    # Separate image check using two native samples. No target box or velocity
    # enters the search. Require a unique correlation peak in both directions.
    w,h = (13,8) if r.class_name=='motorcycle' else (27,13)
    rx,ry = 60,26
    def match(src,dst,x,y):
        if x<rx+w or y<ry+h or y+ry+h>=H or x+rx+w>=W:
            return None
        template = src[y-h:y+h+1,x-w:x+w+1]
        window = dst[y-h-ry:y+h+ry+1,x-w-rx:x+w+rx+1]
        scores = cv2.matchTemplate(window,template,cv2.TM_CCOEFF_NORMED)
        _,q,_,(u,v) = cv2.minMaxLoc(scores)
        scores[max(v-4,0):v+5,max(u-4,0):u+5] = -1
        if q<.8 or q-scores.max()<.06:
            return None
        return x+u-rx, y+v-ry
    x,y = round(r.x),round(r.y)
    dest = match(a,b,x,y)
    src = None if dest is None else match(b,a,*dest)
    if src is None or np.hypot(src[0]-x,src[1]-y)>1:
        return np.nan,np.nan
    return dest[0]-x,dest[1]-y


def inspection(plane,stamp,x,y0):
    w,h = 228,180
    x0 = int(np.clip(round(x)-w//2,0,W-w))
    tile = plane[y0:y0+h,x0:x0+w]
    pad = 38
    dst = np.full((2*h+pad,2*w,3),BG,np.uint8)
    dst[pad:] = cv2.resize(tile,(2*w,2*h),interpolation=cv2.INTER_CUBIC)
    labels = [text(12,19,str(stamp),17,INK,bold=True)]
    for y in range(20,h,20):
        cv2.line(dst,(0,2*y+pad),(8,2*y+pad),INK,1)
        labels.append(text(12,2*y+pad,str(y0+y),15,INK))
    for z in range(-80,100,40):
        cx = 2*(w//2+z)
        cv2.line(dst,(cx,pad-7),(cx,pad),GOLD if z==0 else LIGHT,2)
        if z>=-40:
            labels.append(text(cx,17,str(x0+w//2+z),15,GOLD if z==0 else LIGHT,'mm'))
    titles(dst,labels)
    return dst


def run():
    k, stride = load()
    events = pd.read_csv(base/'changes.csv').sort_values('bracket_lo').reset_index(drop=True)
    mats = stabilization()
    lines = border()
    required, picks, frames, plans = defaultdict(list), defaultdict(list), set(), []
    body, body_tiles = defaultdict(list),{}
    trail = int(np.ceil(DWELL*FPS/stride))*stride
    for i,e in enumerate(events.itertuples()):
        start, end = max(e.start,e.depart-trail),min(e.finish,e.arrive+trail)
        plans.append([e.track_id,start,end])
        q = k[k.piece.eq(e.piece) & k.source_frame.between(start,end)]
        if not np.all(np.diff(q.source_frame)==stride):
            raise ValueError('Cannot validate across a gap')
        for r in q.itertuples():
            required[r.source_frame].append(r)
        frames.update(range(start,end+1))
        for j,stamp in enumerate([start,e.bracket_lo,end-stride]):
            home = q[q.source_frame.eq(stamp)].iloc[0]
            target = q[q.source_frame.eq(stamp+stride)].iloc[0]
            # Between-sample image; this x only centres the crop. No synthetic
            # position is scored or entered into the trajectory.
            x = (home.x+target.x)/2
            y0 = int(round(H*(.25 if home.direction=='E' else .5)/20))*20-20
            picks[stamp+stride//2].append((i,j,x,y0))
        if e.basis.startswith('paint'):
            for side,(a,b) in enumerate([(e.start,e.depart),(e.arrive,e.finish)]):
                # Three distinct intervals throughout each stable bout, not the
                # three best-looking places where the silhouette clears the stripe.
                candidates = np.arange(a,b,stride)
                for j,stamp in enumerate(candidates[np.rint(np.linspace(0,len(candidates)-1,3)).astype(int)]):
                    x = k.loc[k.piece.eq(e.piece)&k.source_frame.between(stamp,stamp+stride),'x'].mean()
                    body[stamp+stride//2].append((e.track_id,side,j,x))
                    frames.add(stamp+stride//2)
    steps, tiles, checks = [],{},[]
    last = None
    for f,raw in images(sorted(frames)):
        plane = cv2.warpPerspective(raw,S @ T @ mats[f],(W,H))
        for i,j,x,y0 in picks[f]:
            tiles[i,j] = inspection(plane,f,x,y0)
            checks.append([i,j,f,events.track_id[i],x,y0])
        for track,side,j,x in body[f]:
            body_tiles[track,side,j] = inspection(plane,f,x,80)
        gray = cv2.cvtColor(plane,cv2.COLOR_BGR2GRAY)
        if last!=f-1:
            active = []
        if active:
            xy, ok = continue_flow(previous,gray,xy)
            valid &= ok
        if f in required:
            rows = {r.piece:r for r in required[f]}
            for r,o,z in active:
                if r.piece not in rows:
                    continue
                n = rows[r.piece]
                dx,dy,inliers = displacement(initial[o:z],xy[o:z],valid[o:z])
                ux,uy = patch_motion(initial_gray,gray,r)
                steps.append([r.track_id,r.source_frame,f,r.x,r.y,n.x,n.y,dx,dy,inliers,z-o,
                              np.hypot(n.x-r.x-dx,n.y-r.y-dy),ux,uy,np.hypot(n.x-r.x-ux,n.y-r.y-uy)])
            active, points, cursor = [], [], 0
            for r in rows.values():
                p = features(gray,r)
                active.append((r,cursor,cursor+len(p)))
                points.append(p)
                cursor += len(p)
            initial = np.concatenate(points)
            initial_gray = gray
            xy = initial.copy()
            valid = np.ones(len(xy),bool)
        last, previous = f,gray
    for track in sorted({t for t,side,j in body_tiles}):
        panel = np.vstack([np.hstack([body_tiles[track,side,j] for j in range(3)]) for side in range(2)])
        save(base/f'body-{track}.jpg',panel)
    for page in range(0,len(events),4):
        image = np.vstack([np.hstack([tiles[i,j] for j in range(3)])
                           for i in range(page,min(page+4,len(events)))])
        save(base/f'verify-{page//4}.jpg',image)
    pd.DataFrame(checks,columns='row col frame track_id crop_x y0'.split()).to_csv(
        base/'verify-index.csv',index=False,float_format='%.2f')
    steps = pd.DataFrame(steps,columns=('track_id start end x0 y0 x1 y1 dx dy inliers features '
                                        'residual_px patch_dx patch_dy patch_error_px').split())
    steps.to_csv(base/'verify-flow.csv',index=False,float_format='%.4f')
    report = []
    for e,(_,start,end) in zip(events.itertuples(),plans):
        d = steps[steps.track_id.eq(e.track_id) & steps.start.ge(start) & steps.end.le(end)]
        if len(d)!=(end-start)//stride:
            raise ValueError('Missing frame in optical check')
        if not d.end.sub(d.start).eq(stride).all():
            raise ValueError('Optical step straddles a detection gap')
        t = k[k.piece.eq(e.piece) & k.source_frame.eq(start)].iloc[0]
        ref = lines['paint' if e.basis=='paint' else (e.link,t.map_part)]
        before = offset(ref,t.x,t.y,t.direction)
        after = offset(ref,d.x1.iloc[-1],d.y1.iloc[-1],t.direction)
        estimate = np.nan
        if d.dx.notna().all():
            estimate = offset(ref,t.x+d.dx.sum(),t.y+d.dy.sum(),t.direction)
        dx,dy = d.dx.fillna(d.patch_dx),d.dy.fillna(d.patch_dy)
        combined = np.nan
        if dx.notna().all():
            combined = offset(ref,t.x+dx.sum(),t.y+dy.sum(),t.direction)
        report.append([e.track_id,start,end,len(d),d.dx.count(),d.residual_px.median(),
                       d.residual_px.max(),before,after,estimate,dx.count(),combined])
    tab = pd.DataFrame(report,columns=('track_id start end steps supported median_error_px '
                                       'max_error_px before_px after_px flow_end_px matched combined_end_px').split())
    tab.to_csv(base/'verify-flows.csv',index=False,float_format='%.4f')
    print(tab.round(2).to_string(index=False))
    marks = pd.read_csv(base.parent/'calibration/approach_transitions.csv')
    indexed = pd.DataFrame(checks,columns='row col frame track_id crop_x y0'.split())
    audit = indexed.merge(marks,on=['track_id','frame'],validate='1:1')
    if len(audit)!=len(checks) or audit.frame.isin(k.source_frame).any():
        raise ValueError('Incorrect between-sample checks')
    for row in audit.itertuples():
        event = events.iloc[row.row]
        t = k[k.piece.eq(event.piece) & k.source_frame.eq(row.frame-stride//2)].iloc[0]
        line = lines['paint' if event.basis=='paint' else (event.link,t.map_part)]
        audit.loc[row.Index,'offset_px'] = offset(line,row.x,row.y,t.direction)
    audit.to_csv(base/'verify-marks.csv',index=False,float_format='%.3f')
    print(audit.pivot(index='track_id',columns='col',values='offset_px').round(1))


if __name__=='__main__':
    cv2.setNumThreads(2)
    run()
