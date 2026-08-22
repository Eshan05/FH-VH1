"""Test for additional visible dashes beyond an existing painted polygon, not past the roadway."""
import json
from approach_views import (np,pd,cv2,base,out,lanes,S,T,links,interp,transform,save,PPM,
                            WINDOWS,FIND,W,H,images,observations,stabilization,BG,INK,titles,text)
from approach_modes import faces
from road_draw import GOLD
from road_metrics import BOUNDARY_FRACTION,station


def obstruction():
    target = base/'persistent-colour.png'
    if target.exists():
        return cv2.imread(str(target),0)>0
    n = np.zeros((H,W),np.uint16)
    for _,im in observations():
        n += np.ptp(im,axis=2)>50
    mask = cv2.dilate(np.uint8(n>.75*len(FIND)),np.ones((7,7),np.uint8))
    save(target,mask*255)
    return mask>0


def rim_votes(views,blocked):
    votes = []
    strength = []
    for g in views:
        high = g-np.maximum(np.roll(g,4,axis=0),np.roll(g,-4,axis=0))
        votes.append((g>140) & (high>13) & ~blocked)
        strength.append(high)
    stable = np.sum(votes,axis=0) > len(views)//2
    return np.where(stable,np.median(strength,axis=0),0)


def anchors(prior,x,votes,width,limit):
    # The existing segment constrains search only. Do not treat the
    # extrapolated line as evidence.
    near = prior[np.argsort(np.abs(prior[:,0]-limit))[:10]]
    pred = np.polyval(np.polyfit(*near.T,1),x)
    reach = round(.18*width)
    yy = np.rint(pred).astype(int)+np.arange(-reach,reach+1)[:,None]
    score = votes[yy,x]
    j = score.argmax(axis=0)
    y = yy[j,np.arange(len(x))]
    ok = score.max(axis=0)>0
    if ok.sum()<6:
        return [], None
    fit = np.polyfit(x[ok],y[ok],1)
    for _ in range(3):
        ok = (score.max(axis=0)>0) & (np.abs(np.polyval(fit,x)-y)<=2)
        if ok.sum()<6:
            return [], None
        fit = np.polyfit(x[ok],y[ok],1)
    chunks = np.split(x[ok],np.flatnonzero(np.diff(x[ok])>6)+1)
    runs = [c for c in chunks if len(c)>=6]
    return [(int(p.min()),int(p.max()),len(p)) for p in runs],fit


def search(name,signal):
    bands = {key:(transform(S,a),transform(S,b)) for key,a,b in lanes()}
    inside,dash = bands['median']
    _,outside = bands['outer']
    prior = np.vstack([inside,dash,outside])
    width = np.median(np.abs((outside-dash)[:,1]))
    axis, = [a for key,a,_ in links() if key==name]
    found,diag = [],[]
    for sign in (-1,1):
        limit = (sign*prior[:,0]).max()*sign
        end = (sign*axis[:,0]).max()*sign
        x = np.arange(np.ceil(min(limit,end)),np.floor(max(limit,end))+1,dtype=int)
        if len(x)<width:
            continue
        mid,c = anchors(dash,x,signal,width,limit)
        rim,r = anchors(outside,x,signal,width,limit)
        diag.append(dict(end=sign,limit=limit,centre=mid,outer=rim))
        if len(mid)<2 or len(rim)<2:
            continue
        last = min(max(sign*v for a,b,_ in runs for v in (a,b)) for runs in (mid,rim))
        if last-sign*limit < width or abs(c[0])>.10 or abs(r[0])>.10:
            continue
        for key,seg,p in faces():
            if key!=name:
                continue
            v = x[(sign*x<=last) & (x>=p.x.min()) & (x<=p.x.max())]
            if len(v)<width:
                continue
            y0 = interp(p[['x','median_y']].values,v)
            y1,y2 = np.polyval(c,v),np.polyval(r,v)
            widths = np.abs(np.r_[y1-y0,y2-y1])
            if (widths.min()<.60*width or widths.max()>1.25*width or
                not np.all((y1-y0)*(y2-y1)>0)):
                continue
            section = pd.DataFrame(dict(x=v,near=y0,split=y1,rim=y2,link=name,
                                        part=2+len(found),end=sign))
            found.append(section)
    columns = 'x near split rim link part end'.split()
    return (pd.concat(found,ignore_index=True) if found else pd.DataFrame(columns=columns)),diag


def contact(section):
    # Unlabelled crops. Only the frame/time and the strip-coordinate rulers
    # are printed, to let a separate inspection judge the centre and side.
    pad = 50
    x0 = (int(section.x.min())-pad)//10*10
    x1 = (int(section.x.max())+pad)//10*10
    low = min(section.near.min(),section.rim.min())
    high = max(section.near.max(),section.rim.max())
    y0 = (int(low)-30)//10*10
    y1 = (int(high)+30)//10*10
    mats = stabilization()
    frames = np.sort(pd.read_csv(out/'positions.csv').source_frame.unique())
    selected = [frames[i] for i in range(4,len(frames),12)]
    tiles = []
    for f,raw in images(selected):
        rect = cv2.warpPerspective(raw,S@T@mats[f],(W,H))
        crop = cv2.resize(rect[y0:y1,x0:x1],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        h,w = crop.shape[:2]
        img = np.full((h+38,w,3),BG,np.uint8)
        img[38:] = crop
        labels = [text(8,18,str(f),18,GOLD)]
        for x in range(x0+50,x1-10,25):
            cx = 2*(x-x0)
            labels.append(text(cx,18,str(x),13,INK,'mm'))
            cv2.line(img,(cx,32),(cx,38),INK,1)
        for y in range(y0+20,y1,20):
            cy = 2*(y-y0)+38
            cv2.line(img,(0,cy),(6,cy),INK,1)
            labels.append(text(9,cy,str(y),14,INK))
        titles(img,labels)
        tiles.append(img)
    n = 3
    sheets = tiles+[np.full_like(tiles[0],BG) for _ in range((-len(tiles))%n)]
    for i in range(0,len(sheets),n*3):
        board = np.vstack([np.hstack(sheets[j:j+n]) for j in range(i,min(i+n*3,len(sheets)),n)])
        save(base/f'cap-{section.part.iloc[0]}-{i//(n*3)}.jpg',board)


def apply_cap(k):
    mask = obstruction()
    cap = pd.read_csv(base/'cap.csv')
    k['extension'] = ''
    for (link,part),p in cap.groupby(['link','part']):
        loc = k.link.eq(link) & k.x.between(p.x.min(),p.x.max())
        g = k[loc]
        if g.lane.notna().any() or g.candidate_lane.notna().any():
            raise ValueError('Paint extension overlaps existing bands')
        if not len(g):
            continue
        a,c,b = [interp(p[['x',col]].values,g.x) for col in ['near','split','rim']]
        u = (g.y-a)/(b-a)
        delta = (g.y-c)/(b-a)
        median = delta<0
        width = np.where(median,np.abs(a-c),np.abs(b-c))
        edge = (u<0)|(u>1)
        shoulder = np.minimum(np.abs(g.y-a),np.abs(g.y-b))<=BOUNDARY_FRACTION*width
        tip = np.minimum(g.x-p.x.min(),p.x.max()-g.x)<=BOUNDARY_FRACTION*width
        border = np.abs(g.y-c)<=BOUNDARY_FRACTION*width
        block = mask[np.rint(g.y).astype(int),np.rint(g.x).astype(int)]
        wrong = g.motion.ne('uncertain') & g.motion.ne(g.direction)
        status = np.select([wrong,edge,block,tip,shoulder,border],
            ['opposite motion','off measured lanes','obstruction','end','road edge','margin'],'assigned')
        s = station(g[['x','y']].values,p[['x','split']].values[::int(p.end.iloc[0])])/PPM
        lane = np.where(status=='assigned',np.where(median,'median','outer'),'')
        k.loc[g.index,'extension'] = lane
        k.loc[g.index,'where'] = lane
        k.loc[g.index,'reason'] = status
        k.loc[g.index,'interior'] = np.isin(status,['assigned','margin'])
        k.loc[g.index,'u'] = u
        k.loc[g.index,'delta'] = delta
        k.loc[g.index,'section_m'] = s
        k.loc[g.index,'basis'] = 'paint end'
        k.loc[g.index,'map_part'] = int(part)
    k['measured_lane'] = k.lane.fillna(k.extension)


def review(k):
    from pathlib import Path
    from approach_audit import match
    marks = pd.read_csv(Path(__file__).with_name('approach_cap_marks.csv'))
    m = match(marks,k)
    q = k.reindex(m.match)
    m['id'] = q.track_id.to_numpy()
    m['lane'] = q.extension.fillna('').to_numpy()
    m['reason'] = q.reason.fillna('missing').to_numpy()
    m['result'] = np.select([m.match.eq(-1),m.lane.eq(''),m.mark.eq('?'),m.lane.eq(m.mark)],
                            ['missing','withheld','ambiguous pick','agree'],'conflict')
    m.drop(columns='match').to_csv(base/'cap-review.csv',index=False,float_format='%.3f')
    print(pd.crosstab(m.mark,m.result))
    print('Conflicts',m[m.result.eq('conflict')].to_string(index=False)[:500])
    print('Newly observed',k[k.extension.ne('')].groupby('extension').agg(
          n=('x','size'), tracks=('track_id','nunique')))


def build():
    k = pd.read_csv(out/'positions.csv')
    name, = k[k.lane.notna()].link.unique()
    v = [cv2.imread(str(base/f'window-{t}.png'),0).astype('float32') for t,_ in WINDOWS]
    mask = obstruction()
    section,diag = search(name,rim_votes(v,mask))
    print(diag)
    (base/'cap-evidence.json').write_text(json.dumps(diag,indent=2))
    section.to_csv(base/'cap.csv',index=False,float_format='%.5f')
    for part,p in section.groupby('part'):
        print('New section',part,p[['x','near','split','rim']].iloc[[0,-1]].round(2))
        contact(p)
        x0,x1 = p.x.min()-60,p.x.max()+60
        lo,hi = round(min(p.rim.min(),p.near.min()))-30,round(max(p.rim.max(),p.near.max()))+30
        copies = []
        for g in [cv2.imread(str(base/'surface.png'),0).astype('float32'),*v]:
            copies.append(cv2.resize(g[lo:hi,x0:x1],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
        save(base/f'stripe-windows-{part}.jpg',np.clip(np.vstack(copies),0,255).astype('uint8'))


if __name__=='__main__':
    cv2.setNumThreads(2)
    build()
