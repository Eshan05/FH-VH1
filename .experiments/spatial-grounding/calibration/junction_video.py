"""Source-footage replays. Smooth pointers only between consecutive observations."""
from dataclasses import dataclass
import sys

from junction_geometry import np, pd, cv2, images, stabilization, save, dest, base, S, T, FPS
from road_base import BG, INK, LIGHT, GOLD, DARK, TURNS, text, titles, pixels, movie, line
from junction_evidence import stride
from junction_geometry import A, layout, unresolved

W, H, TOP, FOOT = 1600, 900, 76, 98
VH = H-TOP-FOOT
RATE = 2
TEAL = (184,232,71)
ORANGE = (81,164,255)
SKY = (255,204,123)
FAINT = (93,91,82)
ARM = {'NW-E':'NW inbound','NW-W':'NW outbound','SE-E':'SE outbound','SE-W':'SE inbound',A:'Side A'}
COLORS = dict(TURNS,returning=GOLD)


def frame_transform(x,y,width):
    s = W/width
    return np.array([[s,0,W/2-x*s],[0,s,VH/2-y*s],[0,0,1.]])


def blend_mat(mats,f,first):
    if f in mats:
        return mats[f]
    lo = f-(f-first)%stride
    t = (f-lo)/stride
    # Only the camera rendering uses an intervening transfer. No map samples added.
    return (1-t)*mats[lo]+t*mats[lo+stride]


def stamp(f):
    total = f/FPS
    return f'{int(total//60):02}:{total%60:05.2f}'


def where(r):
    if pd.isna(r.label):
        return 'Side unresolved'
    if r.basis=='mouth':
        return r.label+' of opening'
    return r.label.capitalize()+' '+{'paint':'lane','paint end':'lane','approach side':'side',
                                    'streams':'stream','geometry':'side'}[r.basis]


def turn_name(a,b):
    if a[:2]==b[:2]:
        return 'returning'
    if a==A or b==A:
        return 'left' if a=='NW-E' or b=='SE-E' else 'right'
    return 'through'


@dataclass
class Trace:
    track: int
    time: np.ndarray
    xy: np.ndarray
    color: tuple

    def render(self,im,f,mat,big=False):
        if not self.time[0]<=f<=self.time[-1]:
            return
        i = np.searchsorted(self.time,f,side='right')-1
        xy = self.xy[:i+1]
        if self.time[i]<f:
            if self.time[i+1]-self.time[i]!=stride:
                raise ValueError('Drawing across a gap')
            xy = np.vstack([xy,self.xy[i]+(f-self.time[i])/stride*(self.xy[i+1]-self.xy[i])])
        path = pixels(mat,xy)
        if len(path)>1:
            line(im,path,self.color,4 if big else 2)
        if big:
            for p in path[:i+1]:
                cv2.circle(im,p,4,DARK,-1,16)
                cv2.circle(im,p,3,self.color,-1,16)
        u = path[-1]
        radius = 26 if big else 12
        cv2.circle(im,u,radius,DARK,6 if big else 5,16)
        cv2.circle(im,u,radius,self.color,3,16)
        if len(path)>1:
            cv2.circle(im,path[0],6,DARK,-1,16)
            cv2.circle(im,path[0],4,self.color,-1,16)


def from_frame(g,color):
    g = g.sort_values('source_frame')
    if not g.source_frame.diff().dropna().eq(stride).all() or g.track_id.nunique()!=1:
        raise ValueError('Invalid line')
    return Trace(int(g.track_id.iloc[0]),g.source_frame.to_numpy(),g[['x','y']].values,color)


def references(im,mat,arms):
    # Only show the physical zones being discussed. A yellow centre is an
    # uncertainty band, not a divider. Clip overlays before drawing the footer.
    skin = im.copy()
    outlines = []
    for key in arms:
        r = layout()[key]
        l,h = r['lo']*r['sign'],r['hi']*r['sign']
        a,b = r['near'],r['rim']
        lo,hi = unresolved(r)
        def band(u,v):
            x = np.array([[l,u],[h,u],[h,v],[l,v]],float)
            return pixels(mat,x[:,::-1] if key==A else x)
        cv2.fillPoly(skin,[band(a,b)],TEAL,16)
        cv2.fillPoly(skin,[band(lo,hi)],GOLD,16)
        outlines.append((band(a,b),band(lo,hi)))
    cv2.addWeighted(im,.85,skin,.15,0,im)
    for a,g in outlines:
        for p,c in [(a,TEAL),(g,GOLD)]:
            for first,last in [(0,1),(2,3)]:
                xy = p[[first,last]]
                d = xy[1]-xy[0]
                div = max(2,int(np.linalg.norm(d)/15))
                for t in range(0,div,2):
                    v = np.rint(xy[0]+np.array([[t],[t+1]])*d/div).astype('int32')
                    cv2.line(im,v[0],v[1],DARK,3,16)
                    cv2.line(im,v[0],v[1],c,1,16)


def scene(raw,cam,mat):
    im = np.full((H,W,3),BG,np.uint8)
    im[TOP:TOP+VH] = cv2.warpPerspective(raw,mat@S@T@cam,(W,VH))
    return im


def dashboard(im,heading,info,f,entries):
    labels = [text(34,36,heading,34,INK,bold=True),text(W-35,36,info+'     /     '+stamp(f),24,LIGHT,'rm')]
    step = (W-56)/len(entries)
    for i,(key,val,color) in enumerate(entries):
        x = round(34+step*i)
        y = H-FOOT
        if i:
            cv2.line(im,(x-16,y+16),(x-16,H-16),FAINT,1)
        labels += [text(x,y+25,key,19,LIGHT), text(x,y+64,val,28,color,bold=True)]
    titles(im,labels)


class Playback:
    def __init__(self):
        self.k = pd.read_csv(dest/'samples.csv')
        self.events = pd.read_csv(dest/'transitions.csv')
        self.ends = pd.read_csv(dest/'endpoints.csv')
        self.mats = stabilization()
        self.samples = pd.read_csv(base/'positions.csv',low_memory=False)
        self.all = {}
        for e in self.events.itertuples():
            h = self.samples[self.samples.piece.eq(e.piece)&self.samples.source_frame.between(
                e.entry_frame-6*stride,e.exit_frame+6*stride)]
            self.all[e.track_id] = from_frame(h,COLORS[e.movement])

    def traffic(self):
        lo,hi = self.samples.source_frame.min(),self.samples.source_frame.max()+stride-1
        return ('junction',lo,hi,list(self.all.values()),frame_transform(1820,164,1136),None)

    def single(self,track):
        e = self.events[self.events.track_id==track].iloc[0]
        p = self.k[self.k.track_id==track]
        pair = self.ends[self.ends.track_id==track].set_index('end')
        lo = int(min(p.source_frame.min(),e.entry_frame-6*stride))
        hi = int(max(p.source_frame.max(),e.exit_frame+6*stride))
        q = self.samples[self.samples.piece.eq(e.piece)&self.samples.source_frame.between(lo,hi)]
        tr = from_frame(q,COLORS[e.movement])
        mid = (np.min(tr.xy,axis=0)+np.max(tr.xy,axis=0))/2
        dw,dh = np.ptp(tr.xy,axis=0)
        width = max(570,dw+204,(dh+130)*W/VH)
        return (f'case-{track}',int(q.source_frame.min()),int(q.source_frame.max()),[tr],
                frame_transform(*mid,width),(e,pair))

    def shot(self,spec,f,raw):
        name,lo,hi,tracks,mat,focus = spec
        im = scene(raw,self.mats[f],mat)
        view = im[TOP:TOP+VH]
        if focus:
            e,p = focus
            references(view,mat,[e.origin,e.destination])
        for t in tracks:
            t.render(view,f,mat,focus is not None)
        if focus:
            a,b = p.loc['in'],p.loc['out']
            def caption(r):
                entry = ARM[r.link]
                if pd.notna(r.age_s) and r.age_s>.0:
                    entry += f'   /   {r.age_s:.1f} s from gate'
                return (entry,where(r),TEAL if pd.notna(r.label) else GOLD)
            title = {'through':'Straight through','left':'Left turn','right':'Right turn'}[e.movement]
            name = f'{title}    /    Track {e.track_id}'
            status = ('Approach' if f<e.entry_frame else 'Crossing' if f<e.exit_frame else 'Departure')
            dashboard(im,name,'Baner Road     /     '+status,f,[
                caption(a),caption(b),('Yellow band','Near the split',GOLD)])
        else:
            q = self.events[self.events.exit_frame<=f]
            counts = q.movement.value_counts()
            dashboard(im,'Baner Road    /    Junction crossings','30 s replay     /     Source time',f,
                      [(label.capitalize(),str(counts.get(label,0)),COLORS[label])
                        for label in ('through','left','right')]+[
                      ('Stable on both ends',f'{q.both.sum()} of {len(q)}',INK)])
        return im

    def render(self,preview):
        primary = self.traffic()
        # Case selection is editorial only. No ID enters a scoring decision.
        cases = [self.single(i) for i in [19,10098,35,121]]
        specs = [primary,*cases]
        if preview:
            for i,spec in enumerate(specs):
                _,lo,hi,*_ = spec
                f = int(lo+(hi-lo)*(.41 if i==0 else .70))
                save(dest/(spec[0]+'.jpg'),self.shot(spec,f,next(images([f]))[1]))
            return
        jobs = [(dest/'junction.mp4',[primary]),(dest/'close-ups.mp4',cases)]
        for target,selection in jobs:
            if target.exists():
                raise FileExistsError(target)
        for target,selection in jobs:
            enc = movie(target,W,H,RATE)
            records = []
            n = 0
            try:
                for spec in selection:
                    name,start,stop,*_ = spec
                    offset = n
                    for f,raw in images(range(start,stop+1,RATE)):
                        enc.stdin.write(self.shot(spec,f,raw).tobytes())
                        n += 1
                    records.append([name,start,f,offset,n-offset])
                    print(name,offset,n-offset,flush=True)
            finally:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError(target)
            pd.DataFrame(records,columns='scene first last offset frames'.split()).to_csv(target.with_suffix('.csv'),index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    Playback().render('--preview' in sys.argv)
