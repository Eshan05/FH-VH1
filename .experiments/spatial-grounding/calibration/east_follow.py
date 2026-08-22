"""Show every sampled image, with a distinct mark for secondary evidence."""
import sys

from east_approach import section, INBOUND, OUTBOUND, dest
from east_replay import run
from east_video import (BG, LIGHT, GOLD, INK, W,H,MINT, S,T, clock, output,
                        pixels, line, window, text, titles, cv2, np, pd)
from junction_transfer import alignment


class Follow:
    def __init__(self, row, tracks, mats):
        self.r = row
        self.mats = mats
        data = tracks[tracks.track_id.eq(row.track_id)&tracks.in_sections].sort_values('source_frame')
        self.frames = data.source_frame.tolist()
        self.extra = data.source.eq('redetection').to_numpy()
        self.events = np.flatnonzero(self.extra)
        self.count = data[data.in_sections].source.value_counts()
        xy = data[['x','y']]
        self.wide = window(-80,-40,.5)
        self.points = pixels(self.wide,xy.values)
        self.xy = xy.values
        # Camera framing can lead the car slightly, but the marker is never smoothed.
        self.centres = xy.rolling(9,center=True,min_periods=1).mean().to_numpy(copy=True)
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.centres[:,0] = self.centres[:,0].clip(self.probes[0].x+145,self.probes[1].x-145)

    def draw(self,f,raw):
        i = self.frames.index(f)
        m = S@T@self.mats[f]
        r = self.r
        frame = np.full((H,W,3),BG,'uint8')
        strip = frame[70:230]
        strip[:] = cv2.warpPerspective(raw,self.wide@m,(W,len(strip)),borderValue=BG)
        for probe in self.probes:
            a,b = pixels(self.wide,[[probe.x,probe.edge_y],[probe.x,probe.median_y]])
            line(strip,np.int32([a,b]),INK,2)
        p = self.points[:i+1]
        for run_pts in np.split(p,np.flatnonzero(np.diff(self.extra[:i+1]))+1):
            if len(run_pts)>1:
                line(strip,run_pts,MINT,2)
        for j in self.events[self.events<=i]:
            cv2.circle(strip,p[j],6,BG,-1,16)
            cv2.circle(strip,p[j],4,GOLD,-1,16)
        colour = GOLD if self.extra[i] else MINT
        cv2.circle(strip,p[-1],8,BG,-1,16)
        cv2.circle(strip,p[-1],6,colour,-1,16)

        x,y = self.centres[i]
        close = window(x-320,y-121,2.5)
        pane = frame[288:893]
        pane[:] = cv2.warpPerspective(raw,close@m,(W,len(pane)),borderValue=BG)
        (cx,cy), = pixels(close,[self.xy[i]])
        for sx in [-1,1]:
            for sy in [-1,1]:
                corner = np.array([cx+sx*110,cy+sy*65])
                pts = np.int32([corner-[sx*27,0],corner,corner-[0,sy*22]])
                line(pane,pts,colour,4)
        label = ('Left approach' if f<r.entry else
                 'Junction' if f<=r.exit else 'Eastbound exit')
        stamp = lambda j: round(25+(W-50)*j/(len(self.frames)-1))
        cv2.line(frame,(25,900),(W-25,900),(88,84,72),4)
        cv2.line(frame,(25,900),(stamp(i),900),MINT,4)
        for j in self.events:
            cv2.line(frame,(stamp(j),894),(stamp(j),906),GOLD,7)
        cv2.circle(frame,(stamp(i),900),6,colour,-1,16)
        status = 'Secondary detection' if self.extra[i] else 'Tracker observation'
        summary = f"Between outer sections:   {self.count.get('tracker',0)} tracked   +   {self.count.get('redetection',0)} re-detected"
        labels = [text(22,35,f'Eastbound    /    Track {r.track_id}',29,INK,bold=True),
                  text(W-22,35,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm'),
                  text(22,259,'Upstream section',21,LIGHT),
                  text(W//2,259,label,24,MINT,'mm',True),
                  text(W-22,259,'Downstream section',21,LIGHT,'rm'),
                  text(22,932,status,23,colour,bold=True),
                  text(W//2,932,summary,22,INK,'mm'),
                  text(W-22,932,'Source samples    /    5 Hz',21,LIGHT,'rm')]
        titles(frame,labels)
        return frame


def main(preview):
    cv2.setNumThreads(2)
    tracks = pd.read_csv(dest/'evidence.csv')
    spans = pd.read_csv(dest/'candidates.csv')
    mats = alignment(run)
    for row in spans[spans.track_id.isin(tracks.track_id)].itertuples():
        view = Follow(row,tracks,mats)
        around = {view.frames[i+d] for i in view.events for d in [-1,0,1]}
        picks = sorted({view.frames[0],row.entry,row.exit,view.frames[-1],
                        int(row.downstream),view.frames[len(view.frames)//2]}|around)
        name = f'follow-{row.track_id}'
        output(name,picks if preview else view.frames,view.draw,preview,picks)
        print(name,len(view.frames))


if __name__=='__main__':
    main('--preview' in sys.argv)
