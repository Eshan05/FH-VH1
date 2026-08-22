"""Synchronized check of the four right turns. Read the actual exported map back in."""
import json
import sys
from approach_views import en
from approach_modes import BAND_GUARD
from junction_views import box
from junction_gates import A
from junction_video import (np,pd,cv2,images,dest,stabilization,S,T,save,movie,W,H,VH,
                            TOP,RATE,from_frame,TEAL,SKY,GOLD,ORANGE,INK,LIGHT,DARK,BG,
                            text,titles,line,pixels,dashboard)
from road_draw import fit

LEFT = 1000
WIDTH,MAP_H = W-LEFT-4,344


def arm(name):
    return 'A' if name==A else name.split('-')[0]


def strip_path(feature):
    g = feature['geometry']
    coords = g['coordinates'][0] if g['type']=='Polygon' else g['coordinates']
    return cv2.perspectiveTransform(en(coords).astype(float)[None],S)[0]


class Turns:
    def __init__(self):
        data = json.loads((dest/'junction.geojson').read_text())
        routes = [(f['properties'],strip_path(f)) for f in data['features']
                  if f['properties']['role']=='observed crossing' and f['properties']['movement']=='right']
        routes.sort(key=lambda pair:pair[0]['entry_frame'])
        obs = pd.read_csv(dest/'samples.csv')
        self.routes = []
        self.mats = stabilization()
        for (e,xy),colour in zip(routes,[TEAL,SKY,ORANGE,(244,153,236)],strict=True):
            z = obs[obs.piece.eq(e['piece'])]
            middle = z[z.source_frame.between(e['entry_frame'],e['exit_frame'])]
            np.testing.assert_allclose(middle[['x','y']],xy,atol=.03,rtol=0)
            side = 'in' if e['origin']==A else 'out'
            if e['origin']!=A and e['destination']!=A:
                raise ValueError('Not a side-A route')
            a,b = [e[side+'_opening_'+key] for key in ('min','max')]
            self.routes.append((e,xy,from_frame(z,colour),a,b))
        all_points = np.vstack([row[2].xy for row in self.routes])
        self.mat = fit(all_points,LEFT,VH,97)
        self.map = fit(all_points,WIDTH,MAP_H,62)
        self.lo = min(r.time[0] for _,_,r,_,_ in self.routes)
        self.hi = max(r.time[-1] for _,_,r,_,_ in self.routes)
        self.panel = self.backdrop(data)

    def backdrop(self,data):
        surface = cv2.imread(str(dest/'surface.png'),0)
        shift = np.array([[1.,0,box[0]],[0,1.,box[1]],[0.,0.,1.]])
        board = np.full((VH,WIDTH,3),BG,np.uint8)
        m = board[:MAP_H]
        ref = cv2.warpPerspective(surface,self.map@shift,(WIDTH,MAP_H))
        m[:] = cv2.addWeighted(m,.9,cv2.cvtColor(ref,cv2.COLOR_GRAY2BGR),.31,0)
        for f in data['features']:
            props = f['properties']
            if props['role']=='estimated link':
                line(m,pixels(self.map,strip_path(f)),(126,125,120),1,False)
            if props['role']=='gate reference' and props['link']==A:
                line(m,pixels(self.map,strip_path(f)),GOLD,1,False)
        labels = [text(18,21,'NW',17,INK,bold=True),text(WIDTH-18,21,'SE',17,INK,'rm',True),
                  text(18,MAP_H-18,'Map fit: OpenStreetMap contributors / ODbL',14,INK)]
        for e,xy,tr,a,b in self.routes:
            line(m,pixels(self.map,xy),tr.color,2)
        head = MAP_H+34
        labels += [text(21,head,'Position across opening A',25,INK,bold=True),
                   text(21,head+32,'Four observations and all reference widths',18,LIGHT)]
        x0,x1 = 119,449
        def axis(u):
            return int(round(x0+(x1-x0)*u))
        y0 = head+77
        cv2.rectangle(board,(axis(.5-BAND_GUARD),y0),(axis(.5+BAND_GUARD),y0+175),(42,54,62),-1)
        for i,(e,_,tr,a,b) in enumerate(self.routes):
            y = y0+21+44*i
            cv2.line(board,(x0,y),(x1,y),(85,86,82),2,16)
            cv2.line(board,(axis(a),y),(axis(b),y),tr.color,7,16)
            labels.extend([text(24,y,f'ID {tr.track}',19,tr.color,bold=True),
                           text(WIDTH-17,y,f'{100*a:.1f} - {100*b:.1f}%',18,INK,'rm')])
        inside = sum(a<=.5+BAND_GUARD and b>=.5-BAND_GUARD for _,_,_,a,b in self.routes)
        labels.extend([text(x0,y0+199,'NW',16,LIGHT,'mm'),text(x1,y0+199,'SE',16,LIGHT,'mm'),
                       text(axis(.5),y0+199,f'{.5-BAND_GUARD:.0%} to {.5+BAND_GUARD:.0%}',16,GOLD,'mm'),
                       text(21,VH-33,f'{inside} of {len(self.routes)} overlap the uncertain middle.',21,INK,bold=True)])
        titles(board,labels)
        return board

    def shot(self,f,raw):
        film = np.full((H,W,3),BG,np.uint8)
        view = film[TOP:TOP+VH,:LEFT]
        view[:] = cv2.warpPerspective(raw,self.mat@S@T@self.mats[f],(LEFT,VH))
        panel = film[TOP:TOP+VH,-WIDTH:]
        panel[:] = self.panel
        entries = []
        for e,_,tr,a,b in self.routes:
            tr.render(view,f,self.mat)
            if tr.time[0]<=f<=tr.time[-1]:
                xy = [np.interp(f,tr.time,row) for row in tr.xy.T]
                point = pixels(self.map,[xy])[0]
                cv2.circle(panel,point,9,DARK,-1,16)
                cv2.circle(panel,point,6,tr.color,-1,16)
            state = ('Before entry' if f<tr.time[0] else 'Approach' if f<e['entry_frame']
                     else 'Crossing' if f<e['exit_frame'] else 'Completed')
            entries.append((f"ID {tr.track}   /   {arm(e['origin'])} to {arm(e['destination'])}",state,tr.color))
        dashboard(film,'Right turns    /    Side A','Baner Road     /     Source time',f,entries)
        return film

    def render(self,preview):
        if preview:
            for f,raw in images([int((self.lo+self.hi)//2),self.lo+6,self.hi-6]):
                save(dest/f'right-{f}.jpg',self.shot(f,raw))
                print('Inspection',f)
            return
        enc = movie(dest/'right-turns.mp4',W,H,RATE)
        count = 0
        try:
            for f,raw in images(range(self.lo,self.hi+1,RATE)):
                enc.stdin.write(self.shot(f,raw).tobytes())
                count += 1
        finally:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Rights encoder')
        pd.DataFrame([['rights',self.lo,f,0,count]],columns='scene first last offset frames'.split()).to_csv(
            dest/'right-turns.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    Turns().render('--preview' in sys.argv)
