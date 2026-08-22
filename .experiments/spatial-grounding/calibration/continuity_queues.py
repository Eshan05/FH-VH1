"""Observed slow groups on the left-hand approach, on the frozen clock."""
import sys

from continuity_bodies import Data, base, folder, INBOUND, images, pd, np, cv2, stride, subsection
from approach_views import S, links, save
from road_metrics import along, distance
from east_video import movie, clock, text, titles, pixels, line, window, BG, INK, MINT, GOLD, LIGHT, DARK

W,H = 1600,900
ROAD = (46,44,39)
PAINT = (81,80,73)
MUTED = (170,164,138)
WEAK = (199,187,167)
PLUM = (168,157,243)


def bracket(view,xy,h):
    a,b = (int(xy[0]),int(xy[1]-h)),(int(xy[0]),int(xy[1]+h))
    cv2.line(view,a,b,DARK,7,16)
    cv2.line(view,a,b,MINT,4,16)


def dot(view,xy,r,shade):
    cv2.circle(view,tuple(xy),r+2,DARK,-1,16)
    cv2.circle(view,tuple(xy),r,shade,-1,16)


def largest(groups):
    return max(groups,key=lambda z:z.centre_m) if groups else None


class Display:
    def __init__(self):
        self.data = v = Data()
        self.status = pd.read_csv(folder/'checked.csv')
        self.by_frame = {f:list(g.itertuples()) for f,g in self.status.groupby('source_frame')}
        self.stats = pd.read_csv(base/'lanes.csv').set_index(['source_frame','lane'])
        self.road = window(0,16)
        self.map = window(0,8)
        self.world = self.map@S
        plate = np.full((262,W,3),(31,29,26),'uint8')
        for name,a,b in links():
            if name==INBOUND:
                cv2.fillPoly(plate,[pixels(self.map,np.vstack([a,b[::-1]]))],ROAD,16)
        labels = []
        for key,g in v.geometry.items():
            ring = pixels(self.world,g.ring)
            cv2.fillPoly(plate,[ring],(62,60,52),16)
            cv2.polylines(plate,[ring],True,(139,135,118),2,16)
            line(plate,pixels(self.world,g.axis),PAINT,2,False)
            stations = np.arange(0,distance(g.axis)[-1],10)
            for s,(x,y) in zip(stations,pixels(self.world,along(g.axis,stations)),strict=True):
                lab_y = 22 if key=='outer' else len(plate)-22
                near_edge = y-34 if key=='outer' else y+34
                cv2.line(plate,(x,near_edge),(x,(lab_y+17 if key=='outer' else lab_y-17)),PAINT,1,16)
                labels.append(text(x,lab_y,f'{int(s)} m',18,LIGHT,'mm'))
        titles(plate,labels)
        self.plate = plate

    def draw_group(self,z,t,near,plane):
        ids = list(map(int,z.ids.split()))
        first,last = t.loc[ids[0]],t.loc[ids[-1]]
        axis = self.data.lanes[z.lane]
        ends = [first.station_m,last.station_m]
        if z.supported:
            # Endpoint marks on the image are translated from the lane axis
            # to the actual lateral position of each outermost body.
            full = pixels(self.world,subsection(axis,z.tail_m,z.head_m))
            line(plane,full,MINT,7)
            for p in full[[0,-1]]:
                bracket(plane,p,16)
            inset = along(axis,[z.tail_m,z.head_m])-along(axis,ends)
            points = t.loc[[ids[0],ids[-1]],['east','north']].values+inset
            for p in pixels(self.road@S,points):
                bracket(near,p,15)
        line(plane,pixels(self.world,subsection(axis,*ends)),GOLD,5)
        for xy in pixels(self.road,t.loc[ids,['x','y']].values):
            dot(near,xy,5,GOLD)

    def row(self,f,lane,groups,y):
        vals = self.stats.loc[(f,lane)]
        members = [z for z in groups if z.lane==lane]
        q = largest(members)
        if vals.groups!=len(members):
            raise ValueError('Missing group in replay')
        median = f'{vals.model_median_kmh:.1f} km/h' if np.isfinite(vals.model_median_kmh) else '-'
        n = f'{q.vehicles} vehicles' if q else '-'
        centre = f'{q.centre_m:.1f} m' if q else '-'
        visible = f'{q.visible_m:.1f} m' if q and q.supported else '-'
        reason = {'speed conflict':'Speed conflict','beyond survey':'Outside limits',
                  'unconfirmed end':'End unclear'}
        verdict = reason.get(q.status,f'Motion: {q.motion_support} of {q.vehicles}') if q else 'No group'
        return [text(25,y,lane.title(),26,INK,bold=True),text(215,y,str(int(vals.centres)),26,INK),
                text(391,y,median,26,INK),text(634,y,n,26,INK),
                text(853,y,centre,27,GOLD if q else LIGHT,bold=True),
                text(1096,y,visible,27,MINT if q and q.supported else LIGHT,bold=True),
                text(1314,y,verdict,23,MINT if q and q.supported else PLUM if q else LIGHT)]

    def frame(self,f,img):
        board = np.full((H,W,3),BG,'uint8')
        near = board[64:294]
        near[:] = cv2.warpPerspective(img,self.road@self.data.clip.matrix(f),(W,len(near)),borderValue=BG)
        plane = board[356:618]
        plane[:] = self.plate
        t = self.data.by_frame[f]
        t = t[t.link.eq(INBOUND)].set_index('track_id')
        groups = self.by_frame.get(f,[])
        for z in groups:
            self.draw_group(z,t,near,plane)
        for r in t.itertuples():
            p = pixels(self.map,[[r.x,r.y]])[0]
            if not (0<=p[0]<W and 0<=p[1]<len(plane)):
                raise ValueError('Cropped point')
            dot(plane,p,7 if r.queue else 5 if r.queue_type else 3,GOLD if r.queue else WEAK)
        labels = [text(24,31,'Eastbound    /    Slow traffic on the left approach',28,INK,bold=True),
                  text(W-24,31,f'Baner Road      /      {clock(f)}      /      Frame {f}',23,LIGHT,'rm'),
                  text(24,323,'Painted lanes',25,INK,bold=True),
                  text(433,323,'Other centres',22,WEAK),text(743,323,'Slow-group centres',22,GOLD),
                  text(1124,323,'Visible ends with image support',22,MINT)]
        dot(board,(409,323),5,WEAK)
        dot(board,(718,323),7,GOLD)
        bracket(board,(1101,323),11)
        for x,title in [(25,'Lane'),(215,'Assigned'),(391,'Median speed'),(634,'Largest group'),
                        (853,'Centre span'),(1096,'Visible span'),(1314,'Image check')]:
            labels.append(text(x,658,title,21,LIGHT))
        for y in (685,810):
            cv2.line(board,(24,y),(W-24,y),PAINT,1,16)
        labels.extend(self.row(f,'outer',groups,715))
        labels.extend(self.row(f,'median',groups,774))
        labels.extend([text(25,837,'Group selected by centre span. Distances follow the measured lane, not a stop line.',21,LIGHT),
                       text(25,872,'The queue can continue beyond the paint. Unassigned vehicles stay visible on the map.',21,LIGHT)])
        titles(board,labels)
        return board


if __name__=='__main__':
    cv2.setNumThreads(2)
    panel = Display()
    stamps = panel.data.clip.frames
    peak = panel.status.loc[panel.status.visible_m.idxmax()]
    preview = '--preview' in sys.argv
    first = int(panel.status.loc[panel.status.status.eq('speed conflict'),'source_frame'].min())
    frames = [stamps[0],first,int(peak.source_frame),stamps[-1]] if preview else stamps
    stream = None if preview else movie(folder.parent/'queues.mp4',W,H,stride)
    try:
        for f,raw in images(frames):
            board = panel.frame(f,raw)
            if preview:
                save(folder/f'check-{f}.jpg',board)
            else:
                if f==int(peak.source_frame):
                    save(folder/'peak.jpg',board)
                stream.stdin.write(board.tobytes())
    finally:
        if stream:
            stream.stdin.close()
            if stream.wait():
                raise RuntimeError('Failed to encode')
