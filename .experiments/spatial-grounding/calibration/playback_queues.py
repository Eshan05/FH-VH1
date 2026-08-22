"""Native camera playback for the frozen slow-group diagnostics."""
from collections import defaultdict
import sys
from playback import (Trails, Level, stamp, fade, sub, ink, composite, symbol, render,
                      src, dest, stride, transform, cv2, np, pd, SHIFT)
from continuity_queues import (Display, W, H, WEAK, PAINT, text, titles, dot, bracket,
                               BG, INK, LIGHT, DARK, GOLD, MINT, S, along)


def tick(layer,pt,w):
    a,b = sub(pt+np.array([[0,-13],[0,13]]))
    cv2.line(layer,tuple(a),tuple(b),ink(DARK,w),6,16,SHIFT)
    cv2.line(layer,tuple(a),tuple(b),ink(MINT,w),3,16,SHIFT)


class LaneFilm:
    def __init__(self):
        self.base = data = Display()
        k = data.data.k
        anchors = pd.read_csv(dest/'anchor-arc.csv')
        self.heads = Trails(k,'queue',data.map,anchors)
        self.vehicle = set(k[k.queue_type].track_id)
        self.gold = set(zip(k.loc[k.queue,'source_frame'],k.loc[k.queue,'track_id']))
        self.level = Level()
        self.near_delta = data.road[:2,2]-data.map[:2,2]
        self.ends = defaultdict(dict)
        for z in data.status[data.status.supported].itertuples():
            f = z.source_frame
            ids = list(map(int,z.ids.split()))
            pair = [ids[0],ids[-1]]
            t = data.data.by_frame[f].set_index('track_id').loc[pair]
            axis = data.data.lanes[z.lane]
            tips = along(axis,[z.tail_m,z.head_m])
            xy = t[['east','north']].values+tips-along(axis,t.station_m.values)
            camera = transform(data.road@S,xy)
            plane = transform(data.world,tips)
            for j,tag in enumerate(pair):
                key = (z.lane,j,tag,t.piece.iloc[j])
                self.ends[f][key] = np.r_[camera[j],plane[j],t.station_m.iloc[j],
                                              z.tail_m if j==0 else z.head_m]
        self.label_frame = None
        self.blank = np.full((H,W,3),BG,'uint8')
        labels = [text(24,31,'Left approach    /    Eastbound slow groups',28,INK,bold=True),
                  text(24,323,'Painted lanes',25,INK,bold=True),
                  text(393,323,'Other centres',22,WEAK),text(724,323,'Slow-group centres',22,GOLD),
                  text(1154,323,'Verified ends',22,MINT)]
        dot(self.blank,(369,323),5,WEAK)
        dot(self.blank,(698,323),7,GOLD)
        bracket(self.blank,(1130,323),11)
        for x,title in [(25,'Lane'),(215,'Assigned'),(391,'Median speed'),(634,'Largest group'),
                        (853,'Centre span'),(1096,'Visible span'),(1314,'Image check')]:
            labels.append(text(x,657,title,21,LIGHT))
        for y in (685,810):
            cv2.line(self.blank,(24,y),(W-24,y),PAINT,1,16)
        labels += [text(25,837,'The table refers to the last sampled frame. A dash means no measurement. Each span follows the painted lane.',21,LIGHT),
                   text(25,872,'Markers move between consecutive samples. Hollow markers provide context only. A slow group can extend beyond the survey.',21,LIGHT)]
        titles(self.blank,labels)

    def tips(self,f,dt):
        # No last-known-value latch. A verified end must belong to this
        # sample, even if the previous and next samples agree with each other.
        past = self.ends.get(f-stride,{})
        future = self.ends.get(f+stride,{})
        for key,v in self.ends.get(f,{}).items():
            w = 1.
            if key in future:
                v = v+(future[key]-v)*dt/stride
            else:
                w -= fade(dt/stride)
            if key not in past:
                w *= .65+.35*fade(dt/stride)
            yield key,v,w

    def plate(self,f):
        if self.label_frame!=f:
            groups = self.base.by_frame.get(f,[])
            self.labels = self.blank.copy()
            tags = [text(W-24,31,f'{stamp(f)}     /     Sample frame {f}',22,LIGHT,'rm')]
            for lane,y in [('outer',715),('median',774)]:
                row = self.base.row(f,lane,groups,y)
                # A change in support changes the value, not the colour
                # of an entire block of text.
                x,py,desc,size,_,align,bold = row[-1]
                row[-1] = text(x,py,desc,size,LIGHT,align,bold)
                tags.extend(row)
            titles(self.labels,tags)
            self.label_frame = f
        return self.labels.copy()

    def frame(self,raw,mat,f,dt):
        board = self.plate(f)
        cam,plane = board[64:294],board[356:618]
        cam[:] = cv2.warpPerspective(raw,self.base.road@mat,(W,len(cam)),borderValue=BG)
        plane[:] = self.base.plate
        a,b = [np.zeros((*p.shape[:2],4),'uint8') for p in [cam,plane]]
        self.level.paint(b,f,dt,self.base.map,5)
        for key,tip,w in self.tips(f,dt):
            curve = self.level.arc(key[0],sorted(tip[4:]))
            points = sub(transform(self.base.map,curve))
            cv2.polylines(b,[points],False,ink(MINT,w),3,16,SHIFT)
            tick(a,tip[:2],w)
            tick(b,tip[2:4],w)
        for tag,_,pt,_,current,alpha in self.heads.heads(f,dt):
            slow = (f,tag) in self.gold
            shade = GOLD if slow else WEAK
            if slow and (f+stride,tag) not in self.gold:
                shade = np.rint(np.array(GOLD)+fade(dt/stride)*(np.array(WEAK)-GOLD))
            radius = 6 if tag in self.vehicle else 3
            symbol(b,sub(pt),shade,radius,alpha,not current)
            if tag in self.vehicle:
                symbol(a,sub(pt+self.near_delta),shade,4,alpha if slow else .72*alpha,not current)
        composite(cam,a)
        composite(plane,b)
        return board


if __name__=='__main__':
    cv2.setNumThreads(2)
    render(LaneFilm(),'queues',(W,H),'--preview' in sys.argv)
