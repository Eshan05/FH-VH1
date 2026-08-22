"""Same source frames: earlier crossing selection, all eastbound traces, one closer look."""
import sys

from approach_views import cv2, np, pd, images, S, T, FPS, save, stabilization
from east_approach import dest, stride
from road_draw import BG, DARK, GOLD, INK, LIGHT, line, movie, pixels, text, titles

W, H = 1600, 960
MINT = (193, 247, 77)
LILAC = (255, 168, 200)


def window(x, y, scale=1):
    return np.array([[scale,0,-scale*x],[0,scale,-scale*y],[0,0,1.]])


def clock(stamp):
    t = stamp/FPS
    return f'{int(t//60):02d}:{t%60:05.2f}'


def trace(pic, points, color, highlight=False):
    if len(points)>1:
        line(pic, points, color, 3 if highlight else 2)
    xy = tuple(points[-1])
    if highlight:
        cv2.circle(pic, xy, 14, DARK, 6, 16)
        cv2.circle(pic, xy, 14, color, 3, 16)
    cv2.circle(pic, xy, 7, DARK, -1, 16)
    cv2.circle(pic, xy, 5, color, -1, 16)


def output(name, frames, draw, preview, snapshots=()):
    stream = None if preview else movie(dest/(name+'.mp4'), W,H,stride)
    try:
        for f,raw in images(frames):
            board = draw(f,raw)
            if preview or f in snapshots:
                save(dest/f'{name}-{f}.jpg',board)
            if stream is not None:
                stream.stdin.write(board.tobytes())
    finally:
        if stream:
            stream.stdin.close()
            if stream.wait():
                raise RuntimeError(f'{name}: encoding failed')


class Approach:
    def __init__(self):
        self.obs = pd.read_csv(dest/'observations.csv')
        self.runs = pd.read_csv(dest/'runs.csv')
        full = self.runs[self.runs.spans_probes]
        self.focus = full.sort_values('samples',ascending=False).iloc[0]
        self.at = dict(tuple(self.obs.groupby('source_frame')))
        self.frames = sorted(self.at)
        self.history = {}
        for _,g in self.obs.groupby('run'):
            xy = g[['x','y']].values
            for i,r in enumerate(g.itertuples()):
                self.history[r.source_frame,r.track_id] = xy[max(0,i-15):i+1]
        old = self.obs.in_crossing_view | self.obs.other_piece_of_crossing_id
        self.old = self.obs[old].track_id.nunique()
        self.mats = stabilization()
        self.mat = window(0,12)
        shift = self.obs[self.obs.run.eq(self.focus.run)].set_index('source_frame').x
        # Smooth the camera only. All dots use the recorded centre at the current sample.
        self.left = (shift.reindex(self.frames).ffill().bfill()
                     .rolling(9,center=True,min_periods=1).mean()-285).clip(0,W-580)
        pts = pixels(self.mat,self.obs[['x','y']].values)
        if not ((pts>=0)&(pts<[W,220])).all():
            raise ValueError('Observed position outside video crop')

    def draw(self,f,raw):
        mat = S@T@self.mats[f]
        plain = cv2.warpPerspective(raw,self.mat@mat,(W,220),borderValue=BG)
        frame = np.full((H,W,3),BG,'uint8')
        old,full = frame[62:282],frame[338:558]
        old[:],full[:] = plain,plain
        focus = self.focus
        now = self.at[f]
        nprior = 0
        for r in now.itertuples():
            p = pixels(self.mat,self.history[f,r.track_id])
            seen = r.in_crossing_view or r.other_piece_of_crossing_id
            if seen:
                trace(old,p,LILAC)
                nprior += 1
            trace(full,p,GOLD if r.run==focus.run else MINT, r.run==focus.run)
        labels = [text(24,30,'Eastbound   /   Left approach',28,INK,bold=True),
                  text(W-24,30,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm'),
                  text(24,309,f'Previous selection    /    {self.old} crossing IDs',24,LILAC,bold=True),
                  text(W-24,309,f'{nprior} plotted now',21,INK,'rm'),
                  text(24,585,f'All eastbound observations    /    {self.obs.track_id.nunique()} IDs',24,MINT,bold=True),
                  text(W-24,585,f'{len(now)} plotted now',21,INK,'rm')]
        close = window(self.left.loc[f], 62, 2)
        detail = frame[614:944,:1160]
        detail[:] = cv2.warpPerspective(raw,close@mat,(1160,330),borderValue=BG)
        g = now[now.run.eq(focus.run)]
        status = 'Before this run' if f<focus['first'] else 'End of run'
        lane = 'Not assigned'
        if len(g):
            pt = pixels(close,self.history[f,focus.track_id])
            pos = pt[-1]
            cv2.circle(detail,pos,31,DARK,6,16)
            cv2.circle(detail,pos,31,GOLD,3,16)
            status = f'{1+(f-int(focus["first"]))//stride} of {int(focus.samples)}'
            if g.measured_lane.notna().all():
                lane = g.measured_lane.iloc[0].capitalize()
        labels.extend([text(1192,659,f'Track {int(focus.track_id)}',32,GOLD,bold=True),
                       text(1192,730,'Consecutive observations',21,LIGHT),
                       text(1192,775,status,30,INK,bold=True),
                       text(1192,843,'Painted lane',21,LIGHT),
                       text(1192,888,lane,30,INK,bold=True)])
        titles(frame, labels)
        return frame


if __name__=='__main__':
    cv2.setNumThreads(2)
    video = Approach()
    preview = '--preview' in sys.argv
    picks = [video.frames[0], int(video.focus['first']),
             video.frames[len(video.frames)//2], video.frames[-1]]
    output('approach',picks if preview else video.frames,video.draw,preview,picks)
