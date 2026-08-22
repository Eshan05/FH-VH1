"""Shared views for inspecting the serialized road-flow layers against the source."""
from functools import lru_cache
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont
from road_metrics import FPS, subsection
from road_strips import (np, pd, cv2, out, capfile, T, en, transform, stabilization,
                         strip_matrix, json)

# OpenCV BGR
BG = (25, 22, 17)
INK = (241, 245, 243)
LIGHT = (171, 175, 164)
DARK = (23, 21, 15)
GOLD = (58, 200, 255)
LANES = {'median': (217, 242, 90), 'outer': (252, 176, 117)}
TURNS = {'through': (161, 239, 84), 'left': (254, 172, 204), 'right': (76, 135, 255)}
W, H = 800, 470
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
        self.cam = fit(transform(np.linalg.inv(T), events), W,H,54)
        p = transform(T, [[0,0],[3840,0]])
        right = (p[1]-p[0]) / np.linalg.norm(p[1]-p[0])
        rot = np.eye(3)
        rot[:2,:2] = [right,[right[1],-right[0]]]
        self.map = fit(transform(rot, events), W,H,62) @ rot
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
