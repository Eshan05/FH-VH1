"""Map, directions and observation-time positions. No interpolated markers."""
import json
import sys

from approach_views import cv2, np, pd, base, S, T, W, H, en, images, FPS, save
from approach_paths import load
from road_draw import View, movie, titles, text, pixels, BG, DARK, INK, TURNS, line
from road_video import base_map

TEAL = (188,244,68)
AMBER = (69,183,255)
SUBTLE = (186,181,169)
BAR = (58,55,49)
FILL = {'median':TEAL,'outer':AMBER,'':INK}
WIDTH,HEIGHT = 1600,1000


def point(im,xy,label,scale=1):
    r = (5 if label else 4)*scale
    cv2.circle(im,xy,r+1,DARK,-1,16)
    cv2.circle(im,xy,r-1,FILL[label],-1 if label else scale,16)


def dashed(img,p,color,step,width=1):
    delta = np.linalg.norm(np.diff(p.astype(float),axis=0),axis=1)
    s = np.r_[0.,np.cumsum(delta)]
    r = np.arange(0,s[-1],step)
    xy = np.rint(np.column_stack([np.interp(r,s,c) for c in p.T])).astype('int32')
    for a,b in zip(xy[::2],xy[1::2]):
        cv2.line(img,a,b,color,width,16)


class Map:
    def __init__(self):
        self.view = View()
        self.background = base_map(self.view)
        self.k,self.stride = load()
        self.groups = dict(tuple(self.k.groupby('source_frame')))
        self.layer = json.loads((base/'approaches.geojson').read_text())['features']
        self.paths = {}
        for g in self.layer:
            if g['properties']['role']!='assigned path':
                continue
            attr = g['properties']
            points = pixels(S,en(g['geometry']['coordinates']))
            for j in range(1,len(points)):
                key = attr['first_frame']+attr['stride']*j,attr['track_id']
                self.paths[key] = points[max(0,j-4):j+1]

    def plan(self,stamp):
        canvas = self.background.copy()
        for r in self.view.cross(stamp).itertuples():
            t = self.view.tracks
            view = t[t.path_id.eq(r.path_id) & t.source_frame.between(max(r.first_frame,stamp-11*self.stride),stamp)]
            p = pixels(self.view.map,view[['east','north']].values)
            if len(p)>1:
                line(canvas,p,TURNS[r.movement],3)
            cv2.circle(canvas,p[-1],8,DARK,-1,16)
            cv2.circle(canvas,p[-1],6,TURNS[r.movement],-1,16)
        return cv2.resize(canvas,(640,376),interpolation=cv2.INTER_AREA)

    def pavement(self,stamp,raw):
        img = cv2.warpPerspective(raw,S@T@self.view.mats[stamp],(W,H))
        overlay = img.copy()
        for g in self.layer:
            a = g['properties']
            tag = a['role']
            if tag not in ['lane','paint extension','unmarked band','reference split']:
                continue
            coords = g['geometry']['coordinates']
            if tag=='reference split':
                curve = pixels(S,en(coords))
                dashed(overlay,curve,INK,8 if a['basis']=='streams' else 4,2)
            else:
                curve = pixels(S,en(coords[0]))
                shade = FILL[a['lane'] if 'lane' in a else a['side']]
                if tag in ['lane','paint extension']:
                    line(overlay,curve,shade,2,False)
                else:
                    dashed(overlay,curve,shade,9,1)
        cv2.addWeighted(overlay,.65,img,.35,0,img)
        p = self.groups[stamp]
        active = p[p.basis.ne('')]
        for r in active.itertuples():
            trail = self.paths.get((stamp,r.track_id))
            if trail is not None:
                line(img,trail,FILL[r.where],1,False)
        for r in active.itertuples():
            point(img,(round(r.x),round(r.y)),r.where)
        return img,active

    def draw(self,stamp,raw):
        img,active = self.pavement(stamp,raw)
        frame = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
        frame[118:468] = img[32:382,:WIDTH]
        frame[580:912,:938] = img[46:378,W-938:]
        frame[555:931,960:] = self.plan(stamp)
        cv2.line(frame,(0,72),(WIDTH,72),BAR,1)
        cv2.line(frame,(0,521),(WIDTH,521),BAR,1)
        cv2.line(frame,(0,954),(WIDTH,954),BAR,1)
        t = (stamp-self.view.frames[0])/FPS
        now = self.view.moves[self.view.moves.last_frame.le(stamp)]
        labels = [
            text(24,36,'Baner Road',31,INK,bold=True),
            text(232,38,'Four carriageways',22,SUBTLE),
            text(606,36,'Median side',21,TEAL),
            text(805,36,'Outer side',21,AMBER),
            text(994,36,'Unassigned',21,INK),
            text(WIDTH-25,36,f'{stamp/FPS:05.1f} s     /     Frame {stamp}',23,INK,'rm',True),
            text(24,976,'Dots: main-link observations only     /     5 samples per second     /     Working height 91.7 m',18,SUBTLE),
            text(WIDTH-24,976,'Map: OpenStreetMap contributors',18,SUBTLE,'rm')]
        for (x,v) in [(586,'median'),(785,'outer'),(974,'')]:
            point(frame,(x,36),v,2)
        def strip(link,y,name,desc,right):
            q = active[active.link.eq(link)]['where']
            labels.extend([text(24,y,name,21,INK,bold=True),text(270,y,desc,20,SUBTLE),
                           text(right-268,y,f'{(q=="median").sum()} median',19,TEAL,'rm',True),
                           text(right-149,y,f'{(q=="outer").sum()} outer',19,AMBER,'rm',True),
                           text(right,y,f'{(q=="").sum()} unassigned',18,INK,'rm')])
        strip('NW-E',95,'NW inbound   \u2192','Painted lanes',1576)
        strip('NW-W',495,'NW outbound   \u2190','Two inferred streams',1576)
        strip('SE-E',552,'SE outbound   \u2192','Side only',918)
        strip('SE-W',932,'SE inbound   \u2190','Side only',918)
        labels.extend([text(966,538,'Junction',20,INK,bold=True),
                       text(1165,538,'Through  '+str(now.movement.eq('through').sum()),19,TURNS['through']),
                       text(1340,538,'Left  '+str(now.movement.eq('left').sum()),19,TURNS['left']),
                       text(1470,538,'Right  '+str(now.movement.eq('right').sum()),19,TURNS['right'])])
        titles(frame,labels)
        cx = round(WIDTH*(t+self.stride/FPS)/self.view.duration)
        cv2.line(frame,(0,HEIGHT-2),(cx,HEIGHT-2),TEAL,3)
        return frame


def render(preview):
    view = Map()
    frames = view.view.frames
    samples = frames if not preview else [frames[i] for i in [0,59,111,149]]
    output = None if preview else movie(base/'carriageways.mp4',WIDTH,HEIGHT,view.stride)
    try:
        for f,raw in images(samples):
            frame = view.draw(f,raw)
            if preview:
                save(base/f'carriageways-{f}.jpg',frame)
            else:
                output.stdin.write(frame.tobytes())
    finally:
        if output:
            output.stdin.close()
            if output.wait():
                raise IOError('Carriageway encoding failed')
    print('Carriageway samples:',len(samples))


if __name__=='__main__':
    cv2.setNumThreads(2)
    render('--preview' in sys.argv)
