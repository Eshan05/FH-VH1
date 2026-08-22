"""Raw-camera A/B of the duplicate-box failure. No splice across the two IDs."""
import sys
from junction_video import (np,pd,cv2,images,S,T,from_frame,blend_mat,movie,text,titles,
                            save,W,H,TOP,VH,RATE,GOLD,TEAL,ORANGE,INK,LIGHT,BG,stamp,stride)
from junction_boxes import trial,returns,dest
from junction_transfer import alignment
from road_draw import pixels,line,fit

PANEL = W//2-2


class Pair:
    def __init__(self):
        choices = pd.read_csv(trial/'crossings.csv')
        r, = choices[(choices.status=='new')&choices.passes_return_test.eq(True)].itertuples()
        old = pd.read_csv(returns/f'input-{r.clip}.csv')
        alt = pd.read_csv(trial/f'input-{r.clip}.csv')
        full = alt[alt.piece==r.piece]
        first = max(r.entry_frame-5*stride,full.source_frame.min())
        last = min(r.exit_frame+5*stride,full.source_frame.max())
        full = full[full.source_frame.between(first,last)]
        # Find fragments only for this visual comparison. Their IDs and positions
        # are never read by either tracker or the movement matcher.
        near = old.merge(full[['source_frame','x','y']],on='source_frame',suffixes=('','_alt'))
        common = near[np.hypot(near.x-near.x_alt,near.y-near.y_alt)<8]
        self.before = [from_frame(s,c) for (_,s),c in zip(
            sorted(common.groupby('piece'),key=lambda g:g[1].source_frame.min()),[GOLD,ORANGE],strict=True)]
        self.after = from_frame(full,TEAL)
        self.first,self.last,self.clip = int(first),int(last),r.clip
        self.at = self.before[0].time[-1]
        if self.at!=self.before[-1].time[0] or set(common.source_frame)!=set(full.source_frame):
            raise ValueError('Unexpected overlap or missing evidence')
        raw = np.load(returns/f'{self.at}.npy')
        boxes = pd.read_csv(trial/'identical.csv')
        obs = pd.read_csv(returns/'tracks.csv')
        obs = obs[(obs.source_frame==self.at)&obs.track_id.isin(t.track for t in self.before)]
        b = boxes[(boxes.frame==self.at)&(boxes['clip']==r.clip)]
        err = np.hypot((b.x1+b.x2)/2-obs.x.mean(),(b.y1+b.y2)/2-obs.y.mean())
        row = b.loc[err.idxmin()]
        groups = raw[(raw[:,:4]==row[['x1','y1','x2','y2']].values).all(axis=1)]
        if len(obs)!=2 or err.min()>4 or set(groups[:,5])!={2,6}:
            raise ValueError('Frame is not the duplicate being diagnosed')
        self.mat = fit(self.after.xy,PANEL,VH,101)
        self.cam = alignment(returns)

    def frame(self,raw,f):
        im = np.full((H,W,3),BG,np.uint8)
        mat = self.mat@S@T@blend_mat(self.cam,f,self.first)
        view = cv2.warpPerspective(raw,mat,(PANEL,VH))
        left,right = im[TOP:TOP+VH,:PANEL],im[TOP:TOP+VH,-PANEL:]
        left[:] = view
        right[:] = view
        first,second = self.before
        if f>self.at:
            line(left,pixels(self.mat,first.xy),first.color,2)
        for t in self.before:
            t.render(left,f,self.mat,True)
        self.after.render(right,f,self.mat,True)
        status = (f'ID {first.track}' if f<self.at else
                  f'IDs {first.track} and {second.track}' if f==self.at else
                  f'ID {second.track}   /   new track')
        sub = (f'Same source    /    {stamp(f)}' if f<self.at else
               f'ID split at frame {self.at}    /    {stamp(f)}')
        titles(im,[text(30,35,'Original detections',33,INK,bold=True),
                   text(W//2+30,35,'Exact duplicates collapsed',33,INK,bold=True),
                   text(30,H-68,sub,22,LIGHT),text(30,H-32,status,32,
                       first.color if f<self.at else second.color,bold=True),
                   text(W//2+30,H-68,f'Same tracker    /    {stamp(f)}',22,LIGHT),
                   text(W//2+30,H-32,f'ID {self.after.track}   /   continuous',32,TEAL,bold=True)])
        return im

    def render(self,preview):
        if preview:
            for f,raw in images([self.at-12,self.at,self.at+78]):
                save(trial/f'pair-{f}.jpg',self.frame(raw,f))
            return
        enc = movie(dest/'box-pair.mp4',W,H,RATE)
        count = 0
        try:
            for f,raw in images(range(self.first,self.last+1,RATE)):
                enc.stdin.write(self.frame(raw,f).tobytes())
                count += 1
        finally:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Pair encoder')
        pd.DataFrame([[self.clip,self.first,f,0,count,self.at]],columns='clip first last offset frames split'.split()).to_csv(
            dest/'box-pair.csv',index=False)
        print(count,'frames, split at',self.at,(self.at-self.first)//RATE)


if __name__=='__main__':
    cv2.setNumThreads(2)
    Pair().render('--preview' in sys.argv)
