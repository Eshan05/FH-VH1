"""Follow everyone crossing the upstream line, regardless of later outcome."""
from east_extent import tracks
from east_replay import run
from east_span import dest, schedule, stride, transform, TO_EN, feature
from east_approach import section, INBOUND, OUTBOUND, save_layer
from east_video import (BG, LIGHT, GOLD, INK, W,H,MINT, S,T, clock, output,
                        pixels, line, window, text, titles, cv2, np, pd)
from junction_transfer import alignment

COLORS = {'far exit':MINT, 'side turn':(238,163,236), 'return':(125,139,255),
          'at cutoff':(255,185,92),'ends early':GOLD}


def entrants():
    data = tracks()
    firsts = pd.read_csv(dest/'sections.csv').dropna(subset=['upstream']).copy()
    firsts['upstream'] = firsts.upstream.astype(int)
    moves = pd.read_csv(dest/'movements.csv')
    end = max(next(iter(schedule().values())))
    stop = section(INBOUND).x.max()
    rows = []
    points = []
    for r in firsts.itertuples():
        g = data[data.track_id.eq(r.track_id)&data.source_frame.ge(r.upstream)].copy()
        moves_after = moves[moves.track_id.eq(r.track_id)&moves.entry.ge(r.upstream)]
        if len(moves_after)>1:
            raise ValueError('Multiple gate pairs: adjudicate rather than picking one')
        to = moves_after.destination.iloc[0] if len(moves_after) else None
        last = int(g.source_frame.iloc[-1])
        if pd.notna(r.downstream):
            status = 'far exit'
        elif to=='south':
            status = 'side turn'
        elif to=='NW-W':
            status = 'return'
        elif last==end:
            status = 'at cutoff'
        elif g.x.max() < stop:
            status = 'ends early'
        else:
            raise ValueError('Unresolved outcome beyond the approach')
        rows.append(dict(track_id=r.track_id,kind=r.kind,upstream=r.upstream,last=last,
                         at_eof=last==end,observed=len(g),pieces=g.piece.nunique(),
                         missing=(last-r.upstream)//stride+1-len(g),last_x=g.x.iloc[-1],
                         last_y=g.y.iloc[-1],strict_exit=to,outcome=status))
        points.append(g.assign(outcome=status))
    return pd.DataFrame(rows),pd.concat(points,ignore_index=True)


def write_tables(table,g):
    table.to_csv(dest/'entrants.csv',index=False,float_format='%.5f')
    g.to_csv(dest/'entrant-points.csv',index=False,float_format='%.8f')
    layers = []
    for pid,a in g.groupby('piece'):
        if not a.source_frame.diff().dropna().eq(stride).all() or a.track_id.nunique()!=1:
            raise ValueError('Gap inside piece')
        en = transform(TO_EN,a[['x','y']].values)
        item = feature('eastbound entry','LineString',en,piece=int(pid),
                       track_id=int(a.track_id.iloc[0]),outcome=a.outcome.iloc[0],
                       first=int(a.source_frame.iloc[0]),last=int(a.source_frame.iloc[-1]),
                       samples=len(a),stride=stride)
        geom = item['geometry']
        if len(a)==1:
            geom.update(type='Point',coordinates=geom['coordinates'][0])
        layers.append(item)
    save_layer('entrants',layers)
    print(pd.crosstab(table.kind,table.outcome))
    print('Steps / pieces / early breaks',len(g),len(layers),table.missing.sum())


class Entries:
    def __init__(self,table,data):
        self.mats = alignment(run)
        self.frames = list(range(int(table.upstream.min()),max(self.mats)+1,stride))
        self.full = window(-80,-114,.5)
        self.close = window(0,12)
        self.table = table
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.chart = np.full((238,W,3),(33,31,26),np.uint8)
        for probe in self.probes:
            x = round((probe.x+80)/2)
            cv2.line(self.chart,(x,0),(x,len(self.chart)),(104,96,92),1)
        self.lines = {}
        self.at = {f:[] for f in self.frames}
        pieces = sorted(data.groupby('piece'),key=lambda t:t[1].outcome.iloc[0]=='far exit')
        for pid,g in pieces:
            pts = pixels(self.full,g[['x','y']].values)
            near = pixels(self.close,g[['x','y']].values)
            if np.any(pts<0) or np.any(pts>=[W,232]):
                raise ValueError('Position outside frame')
            outcome = g.outcome.iloc[0]
            col = COLORS[outcome]
            timeplot = np.array([(x,self.time_y(f)) for x,f in zip(pts[:,0],g.source_frame)],np.int32)
            self.lines[pid] = pts,near,timeplot,col
            for i,f in enumerate(g.source_frame):
                self.at[f].append((pid,i))
            line(self.chart,timeplot,tuple(round(.66*v) for v in col),
                 3 if outcome=='far exit' else 1,False)
            cv2.circle(self.chart,timeplot[-1],3,col,-1,16)

    def time_y(self,frame):
        return 8+round((len(self.chart)-16)*(frame-self.frames[0])/(self.frames[-1]-self.frames[0]))

    def draw(self,f,raw):
        m = S@T@self.mats[f]
        frame = np.full((H,W,3),BG,np.uint8)
        upper,wide,plot = frame[61:285],frame[343:575],frame[635:873]
        for pane,mat,probes in [(upper,self.close,self.probes[:1]),(wide,self.full,self.probes)]:
            pane[:] = cv2.warpPerspective(raw,mat@m,(W,len(pane)),borderValue=BG)
            for r in probes:
                line(pane,pixels(mat,[[r.x,r.edge_y],[r.x,r.median_y]]),INK,2)
        plot[:] = self.chart
        y = self.time_y(f)
        cv2.line(plot,(0,y),(W,y),LIGHT,1,16)
        for pid,i in self.at[f]:
            far,near,graph,col = self.lines[pid]
            for pane,pts in [(wide,far),(upper,near)]:
                a,b = pts[i]
                if not (0<=a<W and 0<=b<len(pane)):
                    continue
                tail = pts[max(0,i-12):i+1]
                if len(tail)>1:
                    line(pane,tail,col,2)
                cv2.circle(pane,(a,b),7,BG,-1,16)
                cv2.circle(pane,(a,b),5,col,-1,16)
            cv2.circle(plot,graph[i],6,BG,-1,16)
            cv2.circle(plot,graph[i],4,col,-1,16)
        count = len(self.table[self.table.upstream.le(f)])
        labels = [text(22,30,'Left approach    /    Eastbound entries',28,INK,bold=True),
                  text(W-22,30,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm'),
                  text(22,313,'Whole road',25,INK,bold=True),
                  text(W-22,313,f'{count} IDs entered       /       {len(self.at[f])} marked now',22,LIGHT,'rm'),
                  text(22,604,'Position along road    /    Time runs downward',23,INK,bold=True),
                  text(W-22,604,'Original samples only      /      Gaps left open',21,LIGHT,'rm'),
                  text(22,917,'Final outcome',22,INK,bold=True)]
        counts = self.table.outcome.value_counts()
        for j,(status,colour) in enumerate(COLORS.items()):
            x = 251+268*j
            cv2.circle(frame,(x,918),8,colour,-1,16)
            caption = {'at cutoff':'open at end','ends early':'end early',
                       'side turn':'side turns'}.get(status,status)
            labels.append(text(x+21,917,f'{counts.get(status,0)}   {caption}',24,colour,bold=True))
        titles(frame,labels)
        return frame


if __name__=='__main__':
    import sys
    cv2.setNumThreads(2)
    table,data = entrants()
    if '--tables' in sys.argv:
        write_tables(table,data)
    else:
        view = Entries(table,data)
        picks = [view.frames[i] for i in [0,len(view.frames)//3,len(view.frames)*2//3,-1]]
        preview = '--preview' in sys.argv
        output('entries',picks if preview else view.frames,view.draw,preview,picks)
