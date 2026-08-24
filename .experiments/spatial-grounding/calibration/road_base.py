"""Road base. See README.md for study names."""

from register import np, pd, cv2, root, repo, capfile, json, en, features, H, transform, dividers
from scene import l2, pose
from functools import lru_cache
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont
from road_metrics import FPS, subsection
from collections import defaultdict

# --- road_strips ---
# Inspect pavement on both sides of the road, without using lane-check labels.


out=root.parent/'road-flow'
src=root.parent/'class-flow'
cal=json.loads((root/'road-fit.geojson').read_text())['calibration']
T=np.array(cal['pixel_to_local_en'])
model=T@np.linalg.inv(H)

def ll(xy):
    return np.round(np.degrees(np.asarray(xy)/l2.EARTH_RADIUS_M/[np.cos(np.radians(pose.latitude)),1])+[pose.longitude,pose.latitude],8)

def stabilization():
    m={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
    m[cal['reference_frame']]=np.eye(3)
    return m

def lanes():
    for a in features:
        if a['properties']['role']=='estimated lane':
            p=en(a['geometry']['coordinates'][0][:-1])
            edge1,edge2=np.split(transform(model,p),2)
            yield a['properties']['lane'],edge1,edge2[::-1]

def basis():
    p=transform(model,np.vstack(list(dividers.values())))
    u=np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0]
    u*=np.sign(u[0])
    v=np.array([-u[1],u[0]])
    near=[q[np.argmin(np.linalg.norm(q-p.mean(0),axis=1))] for d in dividers.values() for q in [transform(model,d)]]
    return np.mean(near,axis=0),u,v

def strip_matrix(ppm):
    center,u,v=basis()
    s=(transform(model,np.vstack(list(dividers.values())))-center)@u
    width=int(np.ceil(s.max()-s.min()+6)*ppm)
    height=26*ppm
    m=np.eye(3)
    m[:2,:2]=np.array([u,-v])*ppm
    m[:2,2]=[(-s.min()+3)*ppm,height/2]-m[:2,:2]@center
    return m,width,height

def strip():
    ppm=16
    m,w,h=strip_matrix(ppm)
    target=out/'road-strip.png'
    if target.exists():
        return cv2.imread(str(target),0),m
    out.mkdir(exist_ok=True)
    k=pd.read_csv(src/'tracks.csv')
    frames=sorted(k.source_frame.unique())[2::5]
    mats=stabilization()
    cap=cv2.VideoCapture(str(capfile))
    cap.set(1,int(frames[0]))
    prev=frames[0]-1
    result=[]
    try:
        for f in frames:
            for _ in range(prev+1,f):
                if not cap.grab():raise IOError('Truncated input')
            ok,image=cap.read()
            if not ok:raise IOError(f)
            plane=cv2.warpPerspective(image,m@T@mats[f],(w,h))
            result.append(cv2.cvtColor(plane,cv2.COLOR_BGR2GRAY))
            prev=f
    finally:
        cap.release()
    gray=np.percentile(result,30,axis=0).astype('uint8')
    cv2.imwrite(str(target),gray)
    return gray,m


def run_road_strips():
    cv2.setNumThreads(3)
    gray,m=strip()
    pic=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for label,line in dividers.items():
        points=transform(m@model,line)
        print(label,points[[0,-1]])
        cv2.polylines(pic,[np.int32(points)],False,(70,230,255),2,16)
    for name,a,b in lanes():
        print(name,np.percentile(np.linalg.norm(a-b,axis=1),[0,50,100]))
        for p in [a,b]:
            cv2.polylines(pic,[np.int32(transform(m,p))],False,(225,239,80),2,16)
    cv2.imwrite(str(out/'road-strip-edges.jpg'),pic)


# --- road_draw ---
# Shared views for inspecting the serialized road-flow layers against the source.


# OpenCV BGR
BG = (25, 22, 17)
INK = (241, 245, 243)
LIGHT = (171, 175, 164)
DARK = (23, 21, 15)
GOLD = (58, 200, 255)
LANES = {'median': (217, 242, 90), 'outer': (252, 176, 117)}
TURNS = {'through': (161, 239, 84), 'left': (254, 172, 204), 'right': (76, 135, 255)}
W, DRAW_H = 800, 470
STRIP = 304


@lru_cache(None)
def font(px, bold):
    name = 'seguisb.ttf' if bold else 'segoeui.ttf'
    return ImageFont.truetype(str(Path('C:/Windows/Fonts') / name), px)


def titles(image, items):
    # Keep colour tuples in BGR in both drawing libraries.
    surface = Image.fromarray(image)
    pen = ImageDraw.Draw(surface)
    for x,y,text,size,shade,align,bold in items:
        face = font(size, bold)
        left,top,right,bottom = pen.textbbox((x,y),text,anchor=align,font=face)
        if left < 0 or top < 0 or right > surface.width or bottom > surface.height:
            raise ValueError(f'Clipped label: {text}')
        pen.text((x,y), text, font=face, fill=shade, anchor=align)
    image[:] = np.asarray(surface)


def text(x,y,label,size=22,color=INK,anchor='lm',bold=False):
    return x,y,label,size,color,anchor,bold


def pixels(matrix, points):
    return np.rint(transform(matrix, np.asarray(points))).astype(np.int32)


def fit(points, width, height, margin):
    centre = (points.min(0) + points.max(0)) / 2
    ratio = np.min((np.array([width, height]) - 2*margin) / np.ptp(points,axis=0))
    frame = np.eye(3)
    frame[:2,:2] *= ratio
    frame[:2,2] = [width/2,height/2] - ratio*centre
    return frame


def movie(target, width, height, stride):
    if target.exists():
        raise FileExistsError(target)
    return subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',
                             f'{width}x{height}','-r',f'30000/{1001*stride}','-i','-','-c:v','libx264',
                             '-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',
                             str(target)],stdin=subprocess.PIPE)


def images(selected):
    cap = cv2.VideoCapture(str(capfile))
    try:
        previous = None
        for stamp in sorted(set(map(int, selected))):
            if previous is None or stamp-previous > 75:
                cap.set(1, stamp)
            else:
                for _ in range(previous+1, stamp):
                    if not cap.grab():
                        raise IOError(stamp)
            ok, image = cap.read()
            if not ok:
                raise IOError(stamp)
            yield stamp, image
            previous = stamp
    finally:
        cap.release()


def line(im, points, colour, width=2, dark=True):
    if dark:
        cv2.polylines(im, [points], False, DARK, width+3, 16)
    cv2.polylines(im, [points], False, colour, width, 16)


class View:
    def __init__(self):
        k = pd.read_csv(out/'positions.csv')
        k[['east','north']] = en(k[['lon','lat']])
        self.stride = int(k.groupby('piece').source_frame.diff().mode().iloc[0])
        self.frames = sorted(k.source_frame.unique())
        self.by_frame = {f: g for f,g in k.groupby('source_frame')}
        self.tracks = k
        self.mats = stabilization()
        self.moves = pd.read_csv(out/'movements.csv').query("model == 'road' and counted")
        self.route_count = self.moves.groupby(['origin','destination']).ngroups
        self.link_name, = k.loc[k.lane.notna(), 'approach'].dropna().unique()
        self.duration = len(self.frames) * self.stride / FPS
        self.groups = pd.read_csv(out/'queues.csv')
        self.counts = pd.read_csv(out/'lanes.csv').query("model == 'road'").set_index(['source_frame','lane'])
        self.scale = pd.read_csv(out/'sensitivity.csv').set_index('model').height_m
        self.features = []
        self.lanes = {}
        for item in json.loads((out/'network.geojson').read_text())['features']:
            props = item['properties']
            geom = item['geometry']
            xy = en(geom['coordinates'][0] if geom['type']=='Polygon' else geom['coordinates'])
            self.features.append((props, xy))
            if props['role']=='lane axis':
                self.lanes[props['lane']] = xy
        events = k[k.movement.isin(TURNS)][['east','north']].to_numpy()
        self.cam = fit(transform(np.linalg.inv(T), events), W,DRAW_H,54)
        p = transform(T, [[0,0],[3840,0]])
        right = (p[1]-p[0]) / np.linalg.norm(p[1]-p[0])
        rot = np.eye(3)
        rot[:2,:2] = [right,[right[1],-right[0]]]
        self.map = fit(transform(rot, events), W,DRAW_H,62) @ rot
        zone = np.vstack([xy for prop,xy in self.features if prop['role']=='lane'])
        s = strip_matrix(16)[0]
        self.strip = fit(transform(s, zone), W*2, STRIP, 78) @ s

    def strip_view(self, stamp, raw):
        im = cv2.warpPerspective(raw, self.strip @ T @ self.mats[stamp], (2*W, STRIP))
        for prop, xy in self.features:
            if prop['role']=='lane':
                edge = pixels(self.strip, xy)
                overlay = im.copy()
                cv2.fillPoly(overlay, [edge], LANES[prop['lane']])
                cv2.addWeighted(overlay,.08,im,.92,0,im)
                line(im, edge, LANES[prop['lane']], 1, False)
        return im

    def decorate(self, im, stamp, name, show_centres=True):
        rows = self.by_frame[stamp]
        selected = self.groups[self.groups.source_frame.eq(stamp) & self.groups.model.eq(name)]
        members = {int(t) for ids in selected.ids for t in ids.split()}
        ratio = self.scale['road'] / self.scale[name]
        for q in selected.itertuples():
            arc = subsection(self.lanes[q.lane], q.tail_m * ratio, q.head_m * ratio)
            pts = pixels(self.strip, arc)
            line(im, pts, GOLD, 5)
            for x,y in pts[[0,-1]]:
                line(im, np.int32([[x,y-13],[x,y+13]]), GOLD, 3)
        labels = []
        for r in rows[rows.lane.notna()].itertuples():
            p = pixels(self.strip, [[r.east,r.north]])[0]
            if r.track_id in members:
                cv2.circle(im,p,11,DARK,5,16)
                cv2.circle(im,p,11,GOLD,3,16)
            elif show_centres:
                cv2.circle(im,p,5,DARK,-1,16)
                cv2.circle(im,p,3,LANES[r.lane],-1,16)
        for q in selected.itertuples():
            arc = subsection(self.lanes[q.lane], q.tail_m * ratio, q.head_m * ratio)
            x,y = np.rint(pixels(self.strip, arc)[[0,-1]].mean(0)).astype(int)
            x = int(np.clip(x, 135, 2*W-135))
            ty = STRIP-28 if y > STRIP/2 else 28
            cv2.line(im,(x, int(y+np.sign(ty-y)*24)),(x,ty),DARK,4,16)
            cv2.line(im,(x, int(y+np.sign(ty-y)*24)),(x,ty),GOLD,2,16)
            cv2.rectangle(im,(x-117,ty-21),(x+117,ty+21),DARK,-1)
            labels.append(text(x,ty,f'{q.vehicles} vehicles   /   {q.span_m:.1f} m',22,GOLD,'mm',True))
        if labels:
            titles(im, labels)
        return selected

    def cross(self, stamp):
        return self.moves[self.moves.first_frame.le(stamp) & self.moves.last_frame.ge(stamp)]


# --- road_ends_view ---
# Endpoint marks: one peak frame per distinct nominal group, before estimating ends.


PPM = 24
CX = 240
CY = 68


def ends(view, r):
    origin = np.array([r.east, r.north])
    line = view.lanes[r.lane]
    u = line[-1]-line[0]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1],u[0]])
    return origin, u, v


def mat(view, r):
    origin, u, v = ends(view,r)
    m = np.eye(3)
    m[:2,:2] = np.array([u,-v])*PPM
    m[:2,2] = [CX,CY] - m[:2,:2]@origin
    return m @ T @ view.mats[r.source_frame]


def marked_tile(view,r,raw):
    tile = cv2.warpPerspective(raw, mat(view,r), (2*CX,2*CY))
    panel = np.full((180,2*CX+10,3),BG,np.uint8)
    panel[:2*CY,:2*CX] = tile
    labels = []
    for x in range(0,2*CX,10):
        shade = GOLD if x==CX else INK
        cv2.line(panel,(x,2*CY),(x,2*CY+(14 if x%40==0 else 6)),shade,1,16)
        if x%40==0:
            labels.append(text(max(x,6),166,str(x),15,shade,'mm'))
    titles(panel,labels)
    cv2.circle(panel,(CX,CY),5,DARK,2,16)
    cv2.circle(panel,(CX,CY),4,GOLD,1,16)
    return panel


def draw(view, held=False):
    q = pd.read_csv(out/'centred-queues.csv').query("model == 'road'")
    peak = q.loc[q.groupby(['lane','ids']).span_m.idxmax()].sort_values('source_frame')
    targets = defaultdict(list)
    if held:
        keys = ['source_frame','track_id']
        eligible = pd.read_csv(src/'tracks.csv')[keys+['queue_type']]
        marked = {int(j) for v in q.ids for j in v.split()}
        k = view.tracks.merge(eligible,on=keys,validate='1:1')
        unseen = k[k.lane.notna() & k.queue_type & ~k.track_id.isin(marked)]
        for i,(track,g) in enumerate(unseen.groupby('track_id')):
            targets[g.source_frame.iloc[len(g)//2]].append((i,[track]))
    else:
        for i,r in enumerate(peak.itertuples()):
            ids = r.ids.split()
            targets[r.source_frame].append((i,[int(ids[0]),int(ids[-1])]))
    canvas = np.full((sum(map(len,targets.values())),180,620 if held else 1110,3),BG,np.uint8)
    for f, raw in images(targets):
        g = view.by_frame[f]
        for i, pair in targets[f]:
            row = canvas[i]
            titles(row, [text(10,49,str(f),21,INK),text(10,93,' / '.join(map(str,pair)),19,GOLD)])
            for j,track in enumerate(pair):
                r = g[g.track_id.eq(track)].iloc[0]
                left = 130 + j*(2*CX + 10)
                row[:,left:left+2*CX+10] = marked_tile(view,r,raw)
    name = 'ends-hold.jpg' if held else 'ends-review.jpg'
    if not cv2.imwrite(str(out/name), np.vstack(canvas)):
        raise IOError('Endpoint review')


def run_road_ends_view():
    cv2.setNumThreads(3)
    import sys
    draw(View(), '--hold' in sys.argv)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "road_strips": run_road_strips,
        "road_ends_view": run_road_ends_view,
    })
