"""Native-rate versions of the same 14 original/updated tracking excerpts."""
import sys
from continuity_cases import cases, checkpoint_labels, window, W, H
from playback import (src, dest, cv2, np, movie, images, matrices, stamp,
                      text, titles, BG, DARK, LIGHT, INK, GOLD, MINT, FPS, stride, sub,
                      ink, SHIFT, composite, fade, pixels, save)

ZOOM = 2.45
TRAIL = 12


class Cue:
    def __init__(self,t,colour):
        self.colour = colour
        self.tag = int(t.track_id.iloc[0])
        self.observed = {r.source_frame:r for r in t.itertuples()}
        self.points = {f:np.array([r.x,r.y]) for f,r in self.observed.items()}
        self.paths = {f:np.array([self.points[f-stride],pt]) for f,pt in self.points.items()
                      if f-stride in self.points and self.observed[f-stride].part==self.observed[f].part}
        # Keep a fixed aperture even if a detector changes class after a gap.
        radius = 40 if t.class_name.iloc[0]=='motorcycle' else 63
        theta = np.deg2rad(np.arange(4)[:,None]*90+np.arange(22,69,2))
        self.arc = radius*np.stack([np.cos(theta),np.sin(theta)],axis=2)
        self.radius = radius

    def current(self,f,dt):
        if f not in self.observed:
            return None
        start = self.points[f]
        if f+stride not in self.paths:
            return start,1.-fade(dt/stride)
        return start+(self.points[f+stride]-start)*dt/stride,1.

    def draw(self,im,origin,f,dt):
        layer = np.zeros((*im.shape[:2],4),np.uint8)
        glow = self.current(f,dt)
        paths = []
        for j in reversed(range(TRAIL)):
            edge = self.paths.get(f-j*stride)
            if edge is not None:
                paths.append((sub((edge-origin)*ZOOM),1.-fade((j+dt/stride)/TRAIL)))
        if glow is not None and dt and f+stride in self.paths:
            paths.append((sub((np.array([self.points[f],glow[0]])-origin)*ZOOM),1.))
        for stroke,width in [(DARK,5),(self.colour,2)]:
            for segment,w in paths:
                cv2.polylines(layer,[segment],False,ink(stroke,w),width,16,SHIFT)
        if glow is not None:
            xy,a = glow
            pt = (xy-origin)*ZOOM
            if not (0<=pt[0]<im.shape[1] and 0<=pt[1]<im.shape[0]):
                raise ValueError(f'Crop missed {self.tag} at {f+dt}')
            # A trail can stay behind, but never a halo at an absent time.
            cv2.circle(layer,tuple(sub(pt)),round(a*self.radius*(1<<SHIFT)),(0,0,0,0),-1,16,SHIFT)
            arcs = list(sub(self.arc+pt))
            for stroke,width in [(DARK,5),(self.colour,3)]:
                cv2.polylines(layer,arcs,False,ink(stroke,a),width,16,SHIFT)
        composite(im,layer)

    def description(self,f):
        v = self.observed.get(f)
        if v is None:
            return 'No sample'
        return {'series':'Cached detection','views':'Multi-view detection'}.get(
            getattr(v,'stage',None),'Fresh detection' if getattr(v,'source','')=='detector' else 'Observed')


class Chapter:
    def __init__(self,scene,total):
        info,self.frames,self.z,self.marks,cam,b,a = scene
        self.focus = [(0,Cue(b,GOLD),'Original'),(760,Cue(a,MINT),'Reviewed')]
        self.guide = cam.to_numpy()
        self.number = info['number']
        self.title = info['appearance'].split(' (')[0].replace('tailgating','behind')
        if b.class_name.iloc[0]=='motorcycle':
            self.title = 'Motorcycle: '+self.title
        self.blank = np.full((H,W,3),BG,np.uint8)
        self.strip = 218
        self.strip_x = 260
        self.over = window(0,-10,.81)
        tags = [text(22,32,f'{self.number:02d}  /  {total}       {self.title[0].upper()+self.title[1:]}',27,INK,bold=True),
                text(W-23,686,'Bar: actual samples    /    Markers move only between consecutive observations',20,LIGHT,'rm')]
        for x,cue,label in self.focus:
            tags.append(text(x+22,308,f'{label}    #{cue.tag}',25,cue.colour,bold=True))
            for i,f in enumerate(self.frames):
                pos = x+self.strip_x+round(self.strip*i/len(self.frames))
                end = x+self.strip_x+round(self.strip*(i+1)/len(self.frames))
                tone = cue.colour if f in cue.observed else (69,66,59)
                self.blank[304:313,pos:end-1] = tone
        titles(self.blank,tags)
        self.cached = None

    def frame(self,i,raw,mat):
        j,dt = divmod(i-self.frames[0],stride)
        f = self.frames[j]
        if f!=self.cached:
            self.cached = f
            self.template = self.blank.copy()
            elapsed = (f-self.z.last_old)/FPS
            caption = 'Last original sample' if elapsed==0 else f'{elapsed:+.1f} s from last original sample'
            tags = [text(23,686,caption,22,INK,bold=True),
                    text(W-23,32,f'{stamp(f)}    /    Sample frame {f}',22,LIGHT,'rm')]
            for x,cue,_ in self.focus:
                tags.append(text(x+722,308,cue.description(f),21,LIGHT,'rm'))
            tags.extend(checkpoint_labels(self.template,self.marks,f))
            titles(self.template,tags)
        board = self.template.copy()
        wide = board[67:274]
        wide[:] = cv2.warpPerspective(raw,self.over@mat,(W,len(wide)),borderValue=BG)
        centre = self.guide[j]+(self.guide[min(j+1,len(self.guide)-1)]-self.guide[j])*dt/stride
        origin = centre-np.array([372,152])/ZOOM
        crop = window(*origin,ZOOM)
        cropimg = cv2.warpPerspective(raw,crop@mat,(744,304),flags=cv2.INTER_CUBIC,borderValue=BG)
        lo,hi = pixels(self.over@np.linalg.inv(crop),[[0,0],[743,303]])
        cv2.rectangle(wide,tuple(lo),tuple(hi),DARK,4,16)
        cv2.rectangle(wide,tuple(lo),tuple(hi),INK,2,16)
        for x,cue,_ in self.focus:
            cursor = x+self.strip_x+round(self.strip*(j+dt/stride)/len(self.frames))
            board[298:319,cursor:cursor+2] = INK
            patch = board[344:648,x:x+744]
            patch[:] = cropimg
            cue.draw(patch,origin,f,dt)
        return board


def run(preview):
    _,_,study = cases(src)
    mats = matrices()
    job = None if preview else movie(dest/'cases.mp4',W,H,1)
    try:
        for scene in study:
            show = Chapter(scene,len(study))
            if preview:
                if show.number not in [1,5,10,13]:
                    continue
                indices = [show.z.last_old,show.z.last_old+stride*3+2]
            else:
                indices = range(show.frames[0],show.frames[-1]+stride)
            for f,img in images(indices):
                board = show.frame(f,img,mats[f])
                if preview:
                    path = dest/f'cases-{show.number}-{f}.jpg'
                    if path.exists():
                        raise FileExistsError(path)
                    save(path,board)
                else:
                    job.stdin.write(board.tobytes())
            print('Chapter',show.number,len(indices),flush=True)
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Encoder failed')


if __name__=='__main__':
    cv2.setNumThreads(2)
    run('--preview' in sys.argv)
