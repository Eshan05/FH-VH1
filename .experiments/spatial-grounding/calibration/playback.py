"""An alternate L4 replay. Never writes positions, assignments or measurements."""
from collections import defaultdict
import sys

from playback_checks import (src, dest, positions, select, stride, matrices, transform, cv2, np, pd, FPS)
from continuity_overview import Show, W, H, BLUE
from continuity_source import images, save
from east_video import (movie, titles, text, pixels, line, BG, INK, LIGHT, DARK, MINT, GOLD)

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


if __name__=='__main__':
    cv2.setNumThreads(2)
    stable = '--stable' in sys.argv
    anchors = pd.read_csv(dest/'anchor-arc.csv') if stable else None
    render(Road(anchors),'stable' if stable else 'road',(W,H),'--preview' in sys.argv)
