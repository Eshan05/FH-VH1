"""Playback review. See README.md for study names."""

import sys
from continuity_base import clips, out, stride, cv2, np, pd, S, T, images, save, primary
from approach_views import register, transform, FPS, PPM, W as ROOFS_W, H as ROOFS_H, base
from east_routes import INBOUND, movie, titles, text, pixels, line, BG, INK, LIGHT, DARK, MINT, GOLD, clock
from road_base import capfile
from collections import defaultdict
from continuity_render import Show, OVERVIEW_W as W, OVERVIEW_H as H, OVERVIEW_BLUE as BLUE, cases, checkpoint_labels, window, W as CASES_W, H as CASES_H
from continuity_physical import Display, QUEUES_W, QUEUES_H, WEAK, PAINT, dot, bracket, along
from approach_routes import continue_flow, displacement
from junction_geometry import flow_points

# --- playback_checks ---
# Source clock, coverage and held-sample checks for the L4 presentation pass.


src = out/'result'
dest = out/'playback'


def frame_mask(table, panel):
    if panel=='map':
        return table.surveyed|table.movement.notna()
    if panel=='entry':
        return table.outcome.notna()
    if panel=='left':
        return table.surveyed & table.link.eq(INBOUND)
    if panel=='queue':
        return table.link.eq(INBOUND)
    raise KeyError(panel)


def select(table,panel):
    active = frame_mask(table,panel)
    # Deliberately do not group by ID: an ID can survive a gap. Only include
    # measured context bracketed by in-scope samples on this very piece.
    before = active.groupby(table.piece).cummax()
    after = active[::-1].groupby(table.piece[::-1]).cummax()
    return table[before & after].assign(current=active)


def positions():
    k = pd.read_csv(src/'map'/'positions.csv',low_memory=False)
    if k.duplicated(['track_id','source_frame']).any() or k.groupby('piece').track_id.nunique().max()!=1:
        raise ValueError('Ambiguous track samples')
    if k.groupby('piece').source_frame.diff().dropna().ne(stride).any():
        raise ValueError('Unobserved edge')
    return k


def clock_check():
    target = dest/'clock.csv'
    if target.exists():
        raise FileExistsError(target)
    cv2.setNumThreads(2)
    clip = next(clips('main'))
    cap = cv2.VideoCapture(str(capfile))
    last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1
    cap.release()
    if not 0<=last-clip.frames[-1]<stride:
        raise ValueError('Unexpected end of source')
    probes = np.array([[0.,0.],[3839,0],[3839,2159],[0,2159],[1920,1080]])
    cols = ['frame','inliers','residual_px','anchor_delta_px','luma','median']+[f'h{i}' for i in range(9)]
    part = dest/'clock.partial.csv'
    rows = []
    if part.exists():
        old = pd.read_csv(part,float_precision='round_trip')
        if list(old.columns)!=cols or old.drop(columns='anchor_delta_px').isna().any().any():
            raise ValueError('Incomplete registration checkpoint')
        if old.frame.tolist()!=list(range(clip.frames[0],clip.frames[0]+len(old))):
            raise ValueError('Different source clock')
        rows = list(old.itertuples(index=False,name=None))
    flushed = len(rows)
    for f,raw,mat,n,err in register(range(clip.frames[0]+len(rows),last+1)):
        delta = np.nan
        if f in clip.mats:
            delta = np.linalg.norm(transform(mat,probes)-transform(clip.mats[f],probes),axis=1).max()
            mat = clip.mats[f]
        # A full-frame brightness step is distinct from a blink in a map symbol.
        grey = cv2.cvtColor(raw[::8,::8],cv2.COLOR_BGR2GRAY)
        rows.append((f,n,err,delta,grey.mean(),np.median(grey),*mat.ravel()))
        if len(rows)%150==0 or f==last:
            pd.DataFrame(rows[flushed:],columns=cols).to_csv(part,index=False,
                                    header=not flushed,mode='a' if flushed else 'x')
            flushed = len(rows)
            print('Registered',len(rows),flush=True)
    clock = pd.DataFrame(rows,columns=cols)
    if len(clock)!=last-clip.frames[0]+1 or clock.anchor_delta_px.max()>1.:
        raise ValueError('Check registration against existing anchors')
    print('Frames',len(clock),'minimum support',clock.inliers.min(),'max residual',clock.residual_px.max())
    print('Worst anchor change',clock.anchor_delta_px.max(),'luma step',clock.luma.diff().abs().max())
    part.rename(target)


def matrices():
    table = pd.read_csv(dest/'clock.csv',float_precision='round_trip')
    h = table[[f'h{i}' for i in range(9)]].to_numpy().reshape(-1,3,3)
    result = dict(zip(table.frame,S@T@h,strict=True))
    clip = next(clips('main'))
    for f in clip.frames:
        np.testing.assert_allclose(result[f],clip.matrix(f),atol=1.e-9,rtol=0)
    return result


def held():
    rows = []
    for clip in clips():
        z = pd.read_csv(src/f'input-{clip.name}.csv',low_memory=False)
        z = z[~z.class_name.isin(['person','bicycle'])].sort_values(['track_id','source_frame'])
        xy = z[['x','y']].values
        v = z.groupby('piece')
        before = v[['x','y']].shift().values
        after = v[['x','y']].shift(-1).values
        ok = (z.source_frame-v.source_frame.shift()).eq(stride)&(v.source_frame.shift(-1)-z.source_frame).eq(stride)
        for name,estimate in [('hold',before),('linear',(before+after)/2)]:
            err = np.linalg.norm(estimate-xy,axis=1)
            for group,mask in [('all',ok),('rider',ok & z.class_name.eq('motorcycle')),
                              ('four wheels',ok & z.class_name.isin(['bus','truck','van','car']))]:
                d = err[mask]
                rows.append((clip.name,group,name,len(d),*np.percentile(d,[50,95,99,100])))
    t = pd.DataFrame(rows,columns='clip group method n p50 p95 p99 worst'.split())
    print(t[t.group.eq('all')].round(2).to_string(index=False))
    t.to_csv(dest/'held.csv',index=False,mode='x')


def audit():
    k = positions()
    rows = []
    for panel in ['left','entry','map']:
        t = select(k,panel)
        for label,z in [('original',t[t.current]),('with_context',t)]:
            gap = z.groupby('track_id').source_frame.diff()
            edges = gap.gt(stride)
            split = gap.ne(stride).cumsum()
            lengths = z.groupby(split).size()
            visible = z.groupby(split).source_frame.last().lt(k.source_frame.max())
            dist = np.hypot(z.x.diff(),z.y.diff()).where(gap.eq(stride),0)
            tail = dist.groupby(split).rolling(20 if panel=='entry' else 13,min_periods=1).sum()
            span = tail.groupby(level=0).last()*(1 if panel=='left' else .5)
            rows.append((panel,label,len(z),len(lengths),lengths.le(2).sum(),edges.sum(),
                         gap.eq(2*stride).sum(),(visible&span.ge(50)).sum()))
    table = pd.DataFrame(rows,columns='panel display samples runs short gaps single erased_50px'.split())
    print(table.to_string(index=False))
    table.to_csv(dest/'coverage.csv',index=False,mode='x')


def run_playback_checks():
    {'clock':clock_check,'coverage':audit,'held':held}[sys.argv[1]]()


# --- playback ---
# An alternate L4 replay. Never writes positions, assignments or measurements.


SHIFT = 4
SUB = 1<<SHIFT


def stamp(f):
    seconds = int(f/FPS)
    return f'{seconds//60:02d}:{seconds%60:02d}'


def sub(points):
    return np.rint(np.asarray(points)*SUB).astype('int32')


def fade(x):
    x = max(0.,min(1.,float(x)))
    return x*x*(3-2*x)


def ink(color,weight):
    return (*[round(z*weight) for z in color],round(255*weight))


def composite(pic,layer):
    # AA strokes are drawn premultiplied; background remains the current source frame.
    inverse = cv2.bitwise_not(cv2.extractChannel(layer,3))
    cv2.multiply(pic,cv2.cvtColor(inverse,cv2.COLOR_GRAY2BGR),dst=pic,scale=1/255)
    cv2.add(pic,cv2.cvtColor(layer,cv2.COLOR_BGRA2BGR),dst=pic)


def symbol(layer,point,tone,radius,weight=1.,hollow=False):
    if weight<=0:
        return
    p = tuple(point)
    cv2.circle(layer,p,(radius+2)*SUB,ink(DARK,weight),-1,16,SHIFT)
    cv2.circle(layer,p,radius*SUB,ink(tone,weight),-1,16,SHIFT)
    if hollow:
        cv2.circle(layer,p,(radius-2)*SUB,ink(DARK,weight),-1,16,SHIFT)


class Trails:
    def __init__(self,table,panel,matrix,anchors=None):
        self.panel = panel
        self.period = 20 if panel=='entry' else 13
        self.size = 5 if panel=='left' else 4
        self.width = self.size-2
        self.rows = defaultdict(list)
        self.history = defaultdict(lambda:defaultdict(list))
        self.ticks = defaultdict(list)
        self.anchor = set()
        self.transfer = {}
        data = select(table,panel)
        arrivals = set()
        if anchors is not None:
            data = data.copy()
            # Only matched, present marker rows are eligible. History is
            # still partitioned by the original piece, never by an alias.
            index = {(r.source_frame,r.track_id):r.Index for r in data.itertuples()}
            for a in anchors.itertuples():
                key = a.frame,a.tag
                if key not in index:
                    continue
                i = index[key]
                prev = a.frame-stride,a.previous
                if data.at[i,'piece']!=a.piece:
                    raise ValueError('Stale display reference')
                data.loc[i,['x','y']] = [a.ax,a.ay]
                self.anchor.add(key)
                if a.handoff and prev in self.anchor:
                    self.transfer[prev] = transform(matrix,np.array([[a.ax,a.ay]]))[0]
                    arrivals.add(key)
        # A plotted edge needs two observed ends, including at the boundary
        # of a lane mask. A returned identity cannot bridge its lost samples.
        for piece,t in data.groupby('piece',sort=False):
            if not t.source_frame.diff().dropna().eq(stride).all():
                raise ValueError('Missing observation inside a displayed piece')
            pts = transform(matrix,t[['x','y']].to_numpy())
            for i,r in enumerate(t.itertuples()):
                f = r.source_frame
                tone = MINT if pd.notna(r.outcome) else BLUE
                point = pts[i]
                future = pts[i+1] if i+1<len(pts) else None
                birth = i==0 and (f,r.track_id) not in arrivals
                self.rows[f].append((r.track_id,piece,point,future,tone,r.current,birth))
                if i:
                    pair = sub(pts[i-1:i+1])
                    self.history[f][tone].append(pair)
                if r.source=='detector':
                    self.ticks[f].append(sub(point))
        self.counts = data[data.current].groupby('source_frame').size().to_dict()
        self.first = min(self.rows)

    def heads(self,f,dt):
        for tag,piece,pt,nxt,tone,current,birth in self.rows.get(f,()):
            if nxt is None:
                nxt = self.transfer.get((f,tag))
            if nxt is None:
                # At a loss, only the last image-space observation can fade.
                # No head survives into a missing analysis time.
                alpha = 1.-fade(dt/stride)
                point = pt
            else:
                alpha = 1.
                point = pt+(nxt-pt)*(dt/stride)
            if birth and f>self.first:
                alpha *= .65+.35*fade(dt/stride)
            yield tag,piece,point,tone,current,alpha

    def draw(self,pic,f,dt,groups=None):
        layer = np.zeros((*pic.shape[:2],4),'uint8')
        current = self.rows.get(f,())
        # Age belongs to each short segment, not to the vehicle. Old geometry
        # expires on its own clock, including after the vehicle has left.
        strokes = []
        for j in reversed(range(self.period)):
            when = f-j*stride
            age = (j+dt/stride)/self.period
            weight = 1.-fade(age)
            for tone,edges in self.history.get(when,{}).items():
                strokes.append((edges,tone,weight))
        if dt:
            steps = defaultdict(list)
            for _,_,pt,nxt,tone,_,_ in current:
                if nxt is not None:
                    steps[tone].append(sub([pt,pt+(nxt-pt)*(dt/stride)]))
            strokes.extend((edges,tone,1.) for tone,edges in steps.items())
        # Draw the outlines together so each joint stays a continuous line.
        for edges,_,weight in strokes:
            cv2.polylines(layer,edges,False,ink(DARK,weight),self.width+3,16,SHIFT)
        for edges,tone,weight in strokes:
            cv2.polylines(layer,edges,False,ink(tone,weight),self.width,16,SHIFT)
        # Replace a high-contrast ring pulse with a small, stationary provenance
        # mark on the observed trail. It fades at the same rate as that trail.
        for j in reversed(range(self.period)):
            for xy in self.ticks.get(f-j*stride,()):
                weight = 1.-fade((j+dt/stride)/self.period)
                symbol(layer,xy,INK,2,weight*.85)
        if groups is not None:
            level,matrix = groups
            level.paint(layer,f,dt,matrix)
        for tag,_,pt,tone,inside,a in self.heads(f,dt):
            symbol(layer,sub(pt),tone,self.size,a,not inside)
            if inside and (f,tag) in self.anchor:
                cv2.circle(layer,tuple(sub(pt)),2*SUB,ink(INK,a),-1,16,SHIFT)
        composite(pic,layer)


class Level:
    """Display time range of a measured queue. No IDs are added to a group."""
    def __init__(self):
        g = pd.read_csv(src/'map'/'groups.csv')
        positions = pd.read_csv(src/'bodies'/'measurements.csv')
        stations = positions[positions.queue].set_index(['source_frame','track_id']).station_m
        self.edges = defaultdict(dict)
        for z in g.itertuples():
            ids = list(map(int,z.ids.split()))
            for i,j in zip(ids,ids[1:]):
                self.edges[z.source_frame][z.lane,i,j] = np.array([stations.at[z.source_frame,i],
                                                                   stations.at[z.source_frame,j]])
        from road_metrics import distance
        from approach_views import lanes,S
        self.paths = {}
        for name,a,b in lanes():
            path = (a+b)/2
            if transform(S,path[[0,-1]])[0,0]>transform(S,path[[0,-1]])[1,0]:
                path = path[::-1]
            self.paths[name] = (distance(path),transform(S,path))

    def arc(self,lane,ends):
        length,xy = self.paths[lane]
        lo,hi = ends
        s = np.r_[lo,length[(length>lo)&(length<hi)],hi]
        return np.column_stack([np.interp(s,length,c) for c in xy.T])

    def paint(self,layer,f,dt,matrix,width=4):
        e = self.edges.get(f,{})
        if not e:
            return
        past = self.edges.get(f-stride,{})
        future = self.edges.get(f+stride,{})
        for key,where in e.items():
            if key in future:
                where = where+(future[key]-where)*dt/stride
                strength = 1.
            else:
                strength = 1.-fade(dt/stride)
            if key not in past:
                strength *= .65+.35*fade(dt/stride)
            pts = sub(transform(matrix,self.arc(key[0],where)))
            cv2.polylines(layer,[pts],False,ink(DARK,strength),width+3,16,SHIFT)
            cv2.polylines(layer,[pts],False,ink(GOLD,strength),width,16,SHIFT)


class Road:
    def __init__(self,anchors=None):
        self.old = old = Show(src/'map')
        k = positions()
        self.top = Trails(k,'left',old.close,anchors)
        self.mid = Trails(k,'entry',old.whole)
        self.bottom = Trails(k,'map',old.geo,anchors)
        self.level = Level()
        self.blank = np.full((H,W,3),BG,'uint8')
        tags = [text(24,30,'Left approach    /    Eastbound',29,INK,bold=True),
                text(24,304,f'Full road    /    {old.n} IDs from the left entry line',25,INK,bold=True),
                text(24,597,'Road geometry    /    Observed paths',25,INK,bold=True),
                text(47,907,'Left-line entrants',22,MINT,bold=True),
                text(346,907,'Other tracks',22,BLUE,bold=True),
                text(622,907,'Context only',22,INK),
                text(987,907,'Re-detection',22,INK),
                text(1287,907,'Slow groups',22,GOLD),
                text(24,959,'Source video at 29.97 fps. Markers move between consecutive samples only. Fading lines show history, not current positions.',21,LIGHT)]
        for x,color in [(26,MINT),(325,BLUE)]:
            cv2.circle(self.blank,(x,907),8,color,-1,16)
        cv2.circle(self.blank,(599,907),7,BLUE,2,16)
        cv2.line(self.blank,(945,907),(973,907),BLUE,2,16)
        cv2.circle(self.blank,(959,907),5,INK,-1,16)
        cv2.line(self.blank,(1245,907),(1272,907),GOLD,5,16)
        if anchors is not None:
            tags[-1] = text(24,959,'Display only: a white centre follows the vehicle body. Dots move between adjacent samples. No line crosses a tracking gap.',21,LIGHT)
        titles(self.blank,tags)
        self.label_frame = None

    def chart(self,f,dt):
        pane = self.old.base.copy()
        self.bottom.draw(pane,f,dt,(self.level,self.old.geo))
        return pane

    def plate(self,f):
        if f!=self.label_frame:
            self.label_frame = f
            self.labels = self.blank.copy()
            titles(self.labels,[text(W-22,30,f'{self.top.counts.get(f,0)} assigned    /    {stamp(f)}',23,LIGHT,'rm'),
                   text(W-22,304,f'{self.mid.counts.get(f,0)} present',22,MINT,'rm'),
                   text(W-22,597,f'{self.bottom.counts.get(f,0)} mapped',22,LIGHT,'rm')])
        return self.labels.copy()

    def frame(self,raw,mat,f,dt):
        board = self.plate(f)
        top,mid = board[62:273],board[335:567]
        for view,matrix,markers,trails in [(top,self.old.close,self.old.probes[:1],self.top),
                                          (mid,self.old.whole,self.old.probes,self.mid)]:
            view[:] = cv2.warpPerspective(raw,matrix@mat,(W,len(view)),borderValue=BG)
            for point in markers:
                line(view,pixels(matrix,[[point.x,point.edge_y],[point.x,point.median_y]]),INK,2)
            trails.draw(view,f,dt)
        board[629:867] = self.chart(f,dt)
        return board


def render(display,name,shape,preview=False):
    mats = matrices()
    frames = sorted(mats)
    first = frames[0]
    # End at the last observation. The source may contain a partial analysis
    # interval beyond it; do not extrapolate or erase all dots at once there.
    last = first+((frames[-1]-first)//stride)*stride
    frames = list(range(first,last+1))
    if preview:
        frames = [first,first+max(1,len(frames)//3),first+round(.78*len(frames)),last-2*stride,last]
    job = None if preview else movie(dest/f'{name}.mp4',*shape,1)
    try:
        for n,(index,raw) in enumerate(images(frames)):
            dt = (index-first)%stride
            board = display.frame(raw,mats[index],index-dt,dt)
            if preview:
                save(dest/f'{name}-{index}.jpg',board)
            else:
                job.stdin.write(board.tobytes())
                if n%400==0:
                    print(name,n,'of',len(frames),flush=True)
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Encoding failed')


def run_playback():
    cv2.setNumThreads(2)
    stable = '--stable' in sys.argv
    anchors = pd.read_csv(dest/'anchor-arc.csv') if stable else None
    render(Road(anchors),'stable' if stable else 'road',(W,H),'--preview' in sys.argv)


# --- playback_cases ---
# Native-rate versions of the same 14 original/updated tracking excerpts.


ZOOM = 2.45
TRAIL = 12


class Cue:
    def __init__(self,t,colour):
        self.colour = colour
        self.tag = int(t.track_id.iloc[0])
        self.observed = {r.source_frame:r for r in t.itertuples()}
        self.points = {f:np.array([r.x,r.y]) for f,r in self.observed.items()}
        self.paths = {f:np.array([self.points[f-stride],pt]) for f,pt in self.points.items()
                      if f-stride in self.points and self.observed[f-stride].part==self.observed[f].part}
        # Keep a fixed aperture even if a detector changes class after a gap.
        radius = 40 if t.class_name.iloc[0]=='motorcycle' else 63
        theta = np.deg2rad(np.arange(4)[:,None]*90+np.arange(22,69,2))
        self.arc = radius*np.stack([np.cos(theta),np.sin(theta)],axis=2)
        self.radius = radius

    def current(self,f,dt):
        if f not in self.observed:
            return None
        start = self.points[f]
        if f+stride not in self.paths:
            return start,1.-fade(dt/stride)
        return start+(self.points[f+stride]-start)*dt/stride,1.

    def draw(self,im,origin,f,dt):
        layer = np.zeros((*im.shape[:2],4),np.uint8)
        glow = self.current(f,dt)
        paths = []
        for j in reversed(range(TRAIL)):
            edge = self.paths.get(f-j*stride)
            if edge is not None:
                paths.append((sub((edge-origin)*ZOOM),1.-fade((j+dt/stride)/TRAIL)))
        if glow is not None and dt and f+stride in self.paths:
            paths.append((sub((np.array([self.points[f],glow[0]])-origin)*ZOOM),1.))
        for stroke,width in [(DARK,5),(self.colour,2)]:
            for segment,w in paths:
                cv2.polylines(layer,[segment],False,ink(stroke,w),width,16,SHIFT)
        if glow is not None:
            xy,a = glow
            pt = (xy-origin)*ZOOM
            if not (0<=pt[0]<im.shape[1] and 0<=pt[1]<im.shape[0]):
                raise ValueError(f'Crop missed {self.tag} at {f+dt}')
            # A trail can stay behind, but never a halo at an absent time.
            cv2.circle(layer,tuple(sub(pt)),round(a*self.radius*(1<<SHIFT)),(0,0,0,0),-1,16,SHIFT)
            arcs = list(sub(self.arc+pt))
            for stroke,width in [(DARK,5),(self.colour,3)]:
                cv2.polylines(layer,arcs,False,ink(stroke,a),width,16,SHIFT)
        composite(im,layer)

    def description(self,f):
        v = self.observed.get(f)
        if v is None:
            return 'No sample'
        return {'series':'Cached detection','views':'Multi-view detection'}.get(
            getattr(v,'stage',None),'Fresh detection' if getattr(v,'source','')=='detector' else 'Observed')


class Chapter:
    def __init__(self,scene,total):
        info,self.frames,self.z,self.marks,cam,b,a = scene
        self.focus = [(0,Cue(b,GOLD),'Original'),(760,Cue(a,MINT),'Reviewed')]
        self.guide = cam.to_numpy()
        self.number = info['number']
        self.title = info['appearance'].split(' (')[0].replace('tailgating','behind')
        if b.class_name.iloc[0]=='motorcycle':
            self.title = 'Motorcycle: '+self.title
        self.blank = np.full((CASES_H,CASES_W,3),BG,np.uint8)
        self.strip = 218
        self.strip_x = 260
        self.over = window(0,-10,.81)
        tags = [text(22,32,f'{self.number:02d}  /  {total}       {self.title[0].upper()+self.title[1:]}',27,INK,bold=True),
                text(CASES_W-23,686,'Bar: actual samples    /    Markers move only between consecutive observations',20,LIGHT,'rm')]
        for x,cue,label in self.focus:
            tags.append(text(x+22,308,f'{label}    #{cue.tag}',25,cue.colour,bold=True))
            for i,f in enumerate(self.frames):
                pos = x+self.strip_x+round(self.strip*i/len(self.frames))
                end = x+self.strip_x+round(self.strip*(i+1)/len(self.frames))
                tone = cue.colour if f in cue.observed else (69,66,59)
                self.blank[304:313,pos:end-1] = tone
        titles(self.blank,tags)
        self.cached = None

    def frame(self,i,raw,mat):
        j,dt = divmod(i-self.frames[0],stride)
        f = self.frames[j]
        if f!=self.cached:
            self.cached = f
            self.template = self.blank.copy()
            elapsed = (f-self.z.last_old)/FPS
            caption = 'Last original sample' if elapsed==0 else f'{elapsed:+.1f} s from last original sample'
            tags = [text(23,686,caption,22,INK,bold=True),
                    text(CASES_W-23,32,f'{stamp(f)}    /    Sample frame {f}',22,LIGHT,'rm')]
            for x,cue,_ in self.focus:
                tags.append(text(x+722,308,cue.description(f),21,LIGHT,'rm'))
            tags.extend(checkpoint_labels(self.template,self.marks,f))
            titles(self.template,tags)
        board = self.template.copy()
        wide = board[67:274]
        wide[:] = cv2.warpPerspective(raw,self.over@mat,(CASES_W,len(wide)),borderValue=BG)
        centre = self.guide[j]+(self.guide[min(j+1,len(self.guide)-1)]-self.guide[j])*dt/stride
        origin = centre-np.array([372,152])/ZOOM
        crop = window(*origin,ZOOM)
        cropimg = cv2.warpPerspective(raw,crop@mat,(744,304),flags=cv2.INTER_CUBIC,borderValue=BG)
        lo,hi = pixels(self.over@np.linalg.inv(crop),[[0,0],[743,303]])
        cv2.rectangle(wide,tuple(lo),tuple(hi),DARK,4,16)
        cv2.rectangle(wide,tuple(lo),tuple(hi),INK,2,16)
        for x,cue,_ in self.focus:
            cursor = x+self.strip_x+round(self.strip*(j+dt/stride)/len(self.frames))
            board[298:319,cursor:cursor+2] = INK
            patch = board[344:648,x:x+744]
            patch[:] = cropimg
            cue.draw(patch,origin,f,dt)
        return board


def run(preview):
    _,_,study = cases(src)
    mats = matrices()
    job = None if preview else movie(dest/'cases.mp4',CASES_W,CASES_H,1)
    try:
        for scene in study:
            show = Chapter(scene,len(study))
            if preview:
                if show.number not in [1,5,10,13]:
                    continue
                indices = [show.z.last_old,show.z.last_old+stride*3+2]
            else:
                indices = range(show.frames[0],show.frames[-1]+stride)
            for f,img in images(indices):
                board = show.frame(f,img,mats[f])
                if preview:
                    path = dest/f'cases-{show.number}-{f}.jpg'
                    if path.exists():
                        raise FileExistsError(path)
                    save(path,board)
                else:
                    job.stdin.write(board.tobytes())
            print('Chapter',show.number,len(indices),flush=True)
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Encoder failed')


def run_playback_cases():
    cv2.setNumThreads(2)
    run('--preview' in sys.argv)


# --- playback_compare ---
# Synchronized excerpts of the original and candidate films. No re-tracking.


COMPARE_W,COMPARE_H = 1568,540
# Source frame cuts and viewports only. These are not inputs to tracking or playback.
SCENES = [
    (10244,10436,564,256,'One coach, changing boxes','The white-centred dot follows the same spot on the vehicle.'),
    (10814,10964,818,420,'Passing the sign','Trails expire by age. The marker can move even when a sign covers part of the roof.'),
    (11474,11678,816,116,'A real observation gap','The three-wheeler loses its green dot by the sign. Nine missing samples stay missing.')
]


def panels(a,b,job,origin,lo,hi,crop,chart,title,note):
    if (lo-origin)%stride or (hi-lo)%stride:
        raise ValueError('Use identical sample times at cuts')
    plate = np.full((COMPARE_H,COMPARE_W,3),BG,'uint8')
    tags = [text(17,28,'Before     /     5 fps',28,INK,bold=True),
            text(803,28,'After     /     29.97 fps',28,MINT,bold=True),
            text(COMPARE_W-18,28,f'{clock(lo)}   to   {clock(hi)}',21,LIGHT,'rm'),
            text(17,494,title,24,INK,bold=True),text(17,524,note,21,LIGHT)]
    titles(plate,tags)
    a.set(1,(lo-origin)//stride)
    b.set(1,lo-origin)
    for i in range(hi-lo):
        if i%stride==0:
            ok,old = a.read()
            if not ok:
                raise IOError('Original stopped')
        ok,new = b.read()
        if not ok:
            raise IOError('Candidate stopped')
        for out,img in [(10,old),(790,new)]:
            plate[59:258,out:out+768] = img[74:273,crop:crop+768]
            plate[269:465,out:out+768] = img[671:867,chart:chart+768]
        job.stdin.write(plate.tobytes())


def compare_render():
    first = next(clips('main')).frames[0]
    a = cv2.VideoCapture(str(src/'road.mp4'))
    b = cv2.VideoCapture(str(dest/'stable.mp4'))
    if not a.isOpened() or not b.isOpened():
        raise FileNotFoundError('Need both road videos')
    job = movie(dest/'compare.mp4',COMPARE_W,COMPARE_H,1)
    try:
        for s in SCENES:
            panels(a,b,job,first,*s)
    finally:
        a.release()
        b.release()
        job.stdin.close()
        if job.wait():
            raise ValueError('Encoder failed')


def run_playback_compare():
    compare_render()


# --- playback_queues ---
# Native camera playback for the frozen slow-group diagnostics.


def tick(layer,pt,w):
    a,b = sub(pt+np.array([[0,-13],[0,13]]))
    cv2.line(layer,tuple(a),tuple(b),ink(DARK,w),6,16,SHIFT)
    cv2.line(layer,tuple(a),tuple(b),ink(MINT,w),3,16,SHIFT)


class LaneFilm:
    def __init__(self):
        self.base = data = Display()
        k = data.data.k
        anchors = pd.read_csv(dest/'anchor-arc.csv')
        self.heads = Trails(k,'queue',data.map,anchors)
        self.vehicle = set(k[k.queue_type].track_id)
        self.gold = set(zip(k.loc[k.queue,'source_frame'],k.loc[k.queue,'track_id']))
        self.level = Level()
        self.near_delta = data.road[:2,2]-data.map[:2,2]
        self.ends = defaultdict(dict)
        for z in data.status[data.status.supported].itertuples():
            f = z.source_frame
            ids = list(map(int,z.ids.split()))
            pair = [ids[0],ids[-1]]
            t = data.data.by_frame[f].set_index('track_id').loc[pair]
            axis = data.data.lanes[z.lane]
            tips = along(axis,[z.tail_m,z.head_m])
            xy = t[['east','north']].values+tips-along(axis,t.station_m.values)
            camera = transform(data.road@S,xy)
            plane = transform(data.world,tips)
            for j,tag in enumerate(pair):
                key = (z.lane,j,tag,t.piece.iloc[j])
                self.ends[f][key] = np.r_[camera[j],plane[j],t.station_m.iloc[j],
                                              z.tail_m if j==0 else z.head_m]
        self.label_frame = None
        self.blank = np.full((QUEUES_H,QUEUES_W,3),BG,'uint8')
        labels = [text(24,31,'Left approach    /    Eastbound slow groups',28,INK,bold=True),
                  text(24,323,'Painted lanes',25,INK,bold=True),
                  text(393,323,'Other centres',22,WEAK),text(724,323,'Slow-group centres',22,GOLD),
                  text(1154,323,'Verified ends',22,MINT)]
        dot(self.blank,(369,323),5,WEAK)
        dot(self.blank,(698,323),7,GOLD)
        bracket(self.blank,(1130,323),11)
        for x,title in [(25,'Lane'),(215,'Assigned'),(391,'Median speed'),(634,'Largest group'),
                        (853,'Centre span'),(1096,'Visible span'),(1314,'Image check')]:
            labels.append(text(x,657,title,21,LIGHT))
        for y in (685,810):
            cv2.line(self.blank,(24,y),(QUEUES_W-24,y),PAINT,1,16)
        labels += [text(25,837,'The table refers to the last sampled frame. A dash means no measurement. Each span follows the painted lane.',21,LIGHT),
                   text(25,872,'Markers move between consecutive samples. Hollow markers provide context only. A slow group can extend beyond the survey.',21,LIGHT)]
        titles(self.blank,labels)

    def tips(self,f,dt):
        # No last-known-value latch. A verified end must belong to this
        # sample, even if the previous and next samples agree with each other.
        past = self.ends.get(f-stride,{})
        future = self.ends.get(f+stride,{})
        for key,v in self.ends.get(f,{}).items():
            w = 1.
            if key in future:
                v = v+(future[key]-v)*dt/stride
            else:
                w -= fade(dt/stride)
            if key not in past:
                w *= .65+.35*fade(dt/stride)
            yield key,v,w

    def plate(self,f):
        if self.label_frame!=f:
            groups = self.base.by_frame.get(f,[])
            self.labels = self.blank.copy()
            tags = [text(QUEUES_W-24,31,f'{stamp(f)}     /     Sample frame {f}',22,LIGHT,'rm')]
            for lane,y in [('outer',715),('median',774)]:
                row = self.base.row(f,lane,groups,y)
                # A change in support changes the value, not the colour
                # of an entire block of text.
                x,py,desc,size,_,align,bold = row[-1]
                row[-1] = text(x,py,desc,size,LIGHT,align,bold)
                tags.extend(row)
            titles(self.labels,tags)
            self.label_frame = f
        return self.labels.copy()

    def frame(self,raw,mat,f,dt):
        board = self.plate(f)
        cam,plane = board[64:294],board[356:618]
        cam[:] = cv2.warpPerspective(raw,self.base.road@mat,(QUEUES_W,len(cam)),borderValue=BG)
        plane[:] = self.base.plate
        a,b = [np.zeros((*p.shape[:2],4),'uint8') for p in [cam,plane]]
        self.level.paint(b,f,dt,self.base.map,5)
        for key,tip,w in self.tips(f,dt):
            curve = self.level.arc(key[0],sorted(tip[4:]))
            points = sub(transform(self.base.map,curve))
            cv2.polylines(b,[points],False,ink(MINT,w),3,16,SHIFT)
            tick(a,tip[:2],w)
            tick(b,tip[2:4],w)
        for tag,_,pt,_,current,alpha in self.heads.heads(f,dt):
            slow = (f,tag) in self.gold
            shade = GOLD if slow else WEAK
            if slow and (f+stride,tag) not in self.gold:
                shade = np.rint(np.array(GOLD)+fade(dt/stride)*(np.array(WEAK)-GOLD))
            radius = 6 if tag in self.vehicle else 3
            symbol(b,sub(pt),shade,radius,alpha,not current)
            if tag in self.vehicle:
                symbol(a,sub(pt+self.near_delta),shade,4,alpha if slow else .72*alpha,not current)
        composite(cam,a)
        composite(plane,b)
        return board


def run_playback_queues():
    cv2.setNumThreads(2)
    render(LaneFilm(),'queues',(QUEUES_W,QUEUES_H),'--preview' in sys.argv)


# --- playback_roofs ---
# Independent checks for alternating points on a previously reviewed footprint.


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
        ok &= (x>=0)&(x<ROOFS_W)&(y>=0)&(y<ROOFS_H)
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
        if persistent is None or persistent.shape!=(ROOFS_H,ROOFS_W):
            raise ValueError('Missing independent road survey mask')
        blocked = cv2.dilate(persistent,np.ones((13,13),np.uint8))>0
    prev = None
    rows = []
    for f,raw in images(times):
        now = cv2.cvtColor(cv2.warpPerspective(raw,mats[f],(ROOFS_W,ROOFS_H)),cv2.COLOR_BGR2GRAY)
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
    fset = {f:cv2.warpPerspective(raw,mats[f],(ROOFS_W,ROOFS_H)) for f,raw in images(probes.frame)}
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


def run_playback_roofs():
    cv2.setNumThreads(2)
    mode = sys.argv[1]
    if mode in ('sheet','challenge'):
        sheet(mode=='challenge')
    elif mode in ('flow','patches','masked'):
        flows(mode)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "playback_checks": run_playback_checks,
        "playback": run_playback,
        "playback_cases": run_playback_cases,
        "playback_compare": run_playback_compare,
        "playback_queues": run_playback_queues,
        "playback_roofs": run_playback_roofs,
    })
