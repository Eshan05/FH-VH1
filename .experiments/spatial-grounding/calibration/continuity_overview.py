"""Full road at source time: all on the approach, entry cohort, and measured map."""
import json
import sys
from collections import defaultdict

from continuity_map import folder,trial,INBOUND
from continuity_source import clips,images,stride,cv2,pd,np,window,save
from approach_views import links,lanes,S,en
from east_approach import section,OUTBOUND
from east_video import movie,clock,text,titles,pixels,line,BG,INK,MINT,GOLD,LIGHT,DARK

W,H = 1600,1000
WEAK = (185,165,150)
BLUE = (255,193,88)


def visible(mat,t,width,height):
    points = pixels(mat,t[['x','y']].values)
    if np.any((points<0)|(points>=[width,height])):
        raise ValueError('Centre outside view')
    return points


class Overlay:
    def __init__(self,t,mat,w,h):
        self.now = defaultdict(list)
        self.paths = []
        for _,g in t.groupby('piece'):
            cut = (g.source_frame.diff()!=stride).cumsum()
            for _,run in g.groupby(cut):
                pos = visible(mat,run,w,h)
                for i,r in enumerate(run.itertuples()):
                    self.now[r.source_frame].append((pos,i,r))
                self.paths.append(pos)

    def draw(self,pic,f,colour,n=13,small=False):
        now = self.now[f]
        for path,i,r in now:
            if i:
                line(pic,path[max(0,i-n):i+1],colour(r),2 if small else 3)
        for path,i,r in now:
            pt = tuple(path[i])
            size = 4 if small else 5
            cv2.circle(pic,pt,size+2,DARK,-1,16)
            cv2.circle(pic,pt,size,colour(r),-1,16)
            if r.source=='detector':
                cv2.circle(pic,pt,size+5,INK,2,16)
        return len(now)


class Show:
    def __init__(self,location=None):
        location = folder if location is None else location
        self.c = next(clips('main'))
        self.close = window(0,16)
        self.whole = window(-80,-104,.5)
        self.geo = window(-80,-111,.5)
        t = pd.read_csv(location/'positions.csv',low_memory=False)
        scope = t.surveyed & t.link.eq(INBOUND)
        self.all = Overlay(t[scope],self.close,W,211)
        self.from_left = Overlay(t[t.outcome.notna()],self.whole,W,232)
        self.n = t[t.outcome.notna()].track_id.nunique()
        self.allmap = Overlay(t[t.surveyed|t.movement.notna()],self.geo,W,238)
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.base = np.full((238,W,3),(32,30,26),'uint8')
        for name,a,b in links():
            ring = pixels(self.geo,np.vstack([a,b[::-1]]))
            cv2.fillPoly(self.base,[ring],(51,48,43),16)
            cv2.polylines(self.base,[ring],True,(88,81,72),1,16)
        for _,a,b in lanes():
            ring = pixels(self.geo@S,np.vstack([a,b[::-1]]))
            cv2.polylines(self.base,[ring],True,(141,150,147),1,16)
        for u in json.loads((location/'movements.geojson').read_text())['features']:
            pts = pixels(self.geo@S,en(u['geometry']['coordinates']))
            cv2.polylines(self.base,[pts],False,(49,66,60),1,16)
        self.groups = defaultdict(list)
        for r in json.loads((location/'queues.geojson').read_text())['features']:
            pts = pixels(self.geo@S,en(r['geometry']['coordinates']))
            self.groups[r['properties']['source_frame']].append(pts)

    def frame(self,f,img):
        pic = np.full((H,W,3),BG,'uint8')
        m = self.c.matrix(f)
        view,wide,mapview = pic[62:273],pic[335:567],pic[629:867]
        for frame,mat,probes in [(view,self.close,self.probes[:1]),(wide,self.whole,self.probes)]:
            frame[:] = cv2.warpPerspective(img,mat@m,(W,len(frame)),borderValue=BG)
            for z in probes:
                line(frame,pixels(mat,[[z.x,z.edge_y],[z.x,z.median_y]]),INK,2)
        top = self.all.draw(view,f,lambda r:MINT if pd.notna(r.outcome) else BLUE)
        middle = self.from_left.draw(wide,f,lambda r:MINT,20,True)
        mapview[:] = self.base
        total = self.allmap.draw(mapview,f,
                  lambda r:MINT if pd.notna(r.outcome) else BLUE,13,True)
        for pts in self.groups[f]:
            line(mapview,pts,GOLD,4)
            for xy in pts[[0,-1]]:
                cv2.circle(mapview,tuple(xy),4,GOLD,-1,16)
        labels = [text(24,30,'Left approach    /    Eastbound',29,INK,bold=True),
                  text(W-22,30,f'{top} assigned here      /      {clock(f)}      /      Frame {f}',23,LIGHT,'rm'),
                  text(24,304,f'Full road    /    {self.n} IDs from the left entry line',25,INK,bold=True),
                  text(W-22,304,f'{middle} present now',22,MINT,'rm'),
                  text(24,597,'Road geometry    /    All surveyed links and continuous crossings',25,INK,bold=True),
                  text(W-22,597,f'{total} positions now',22,LIGHT,'rm'),
                  text(47,907,'Left-line entrants',23,MINT,bold=True),
                  text(383,907,'Other tracks',23,BLUE,bold=True),
                  text(715,907,'Added detector sample',23,INK,bold=True),
                  text(1130,907,'Slow groups on painted lanes',23,GOLD,bold=True),
                  text(24,959,'Same camera and clock throughout. Trails stop at missing samples. Group spans run from centre to centre.',22,LIGHT)]
        for x,colour in [(26,MINT),(360,BLUE),(691,INK)]:
            cv2.circle(pic,(x,907),8,colour,2 if colour==INK else -1,16)
        cv2.line(pic,(1094,907),(1115,907),GOLD,5,16)
        titles(pic,labels)
        return pic


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--traffic' in sys.argv:
        from continuity_traffic import trial
        folder = trial/'map'
    elif '--result' in sys.argv:
        from continuity_result import trial
        folder = trial/'map'
    display = Show()
    preview = '--preview' in sys.argv
    frames = display.c.frames
    picks = [frames[0],frames[104],frames[191],frames[-1]]
    movie_out = None if preview else movie(trial/'road.mp4',W,H,stride)
    try:
        for f,img in images(picks if preview else frames):
            board = display.frame(f,img)
            if preview:
                save(trial/f'road-{f}.jpg',board)
            else:
                movie_out.stdin.write(board.tobytes())
    finally:
        if movie_out:
            movie_out.stdin.close()
            if movie_out.wait():
                raise RuntimeError('Failed to encode')
