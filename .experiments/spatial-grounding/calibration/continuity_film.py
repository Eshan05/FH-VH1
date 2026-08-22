"""Source playback of a complete left-to-right chain, including every gap."""
import sys
from continuity_source import pd, np, cv2, clips, out, stride, images, window, save
from continuity_score import control
from east_extent import outer, section, INBOUND, OUTBOUND
from east_video import movie, clock, BG, INK, LIGHT, DARK, GOLD, MINT, LILAC, titles, text, line, pixels

W,H = 1504,820
OLD = [GOLD,(246,161,119),LILAC,(111,147,251)]
BLUE = (255,207,112)
SOFT = (72,66,57)


def ring(pic,p,r,col):
    xy = tuple(p)
    cv2.circle(pic,xy,r,DARK,6,16)
    cv2.circle(pic,xy,r,col,3,16)


def play(frames,clip,draw,dest,preview=False):
    job = None if preview else movie(dest,W,H,stride)
    try:
        for f,raw in images(frames):
            mat = clip.matrix(f)
            img = draw(f,raw,mat)
            if preview:
                save(dest.with_name(f'{dest.stem}-{f}.jpg'),img)
            else:
                job.stdin.write(img.tobytes())
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Video encoding failed')


def segmented(t):
    # The piece is recomputed to make drawing a line across lost time impossible.
    v = t.sort_values(['track_id','source_frame']).copy()
    v['part'] = (v.track_id.ne(v.track_id.shift())|v.source_frame.diff().ne(stride)).cumsum()
    return v


def trails(img,mat,df,f,palette,extent=None):
    t = df[df.source_frame<=f]
    if extent is not None:
        t = t[t.source_frame>=f-stride*extent]
    for _,g in t.groupby('part'):
        pts = pixels(mat,g[['x','y']].values)
        color = palette[g.track_id.iat[0]]
        if len(pts)>1:
            line(img,pts,color,2)
        elif len(pts):
            cv2.circle(img,tuple(pts[-1]),2,color,-1,16)


def camera(g,frames):
    # Only the camera crop is interpolated, never a point or an ID.
    return (g.set_index('source_frame')[['x','y']].reindex(frames).interpolate()
              .bfill().rolling(7,center=True,min_periods=1).mean())


class Rider:
    def __init__(self,folder):
        self.clip = next(clips('main'))
        self.folder = folder
        t = pd.read_csv(folder/f'input-{self.clip.name}.csv',low_memory=False)
        candidates = pd.DataFrame(outer(t)).dropna().query('kind=="motorcycle"')
        if len(candidates)!=1:
            raise ValueError('Choose the example explicitly if multiple riders cross both sections')
        tag = self.tag = int(candidates.track_id.iloc[0])
        self.seq = segmented(t[t.track_id.eq(tag)])
        original = control(self.clip,'original')
        ids = self.seq.observed_id.dropna().unique()
        self.before = segmented(original[original.track_id.isin(ids)])
        self.colors = dict(zip(ids,OLD,strict=True))
        self.frames = list(range(int(self.seq.source_frame.min()),int(self.seq.source_frame.max())+1,stride))
        self.cam = camera(self.seq,self.frames)
        self.over = window(0,-68,.5)
        self.probes = [section(INBOUND).iloc[0],section(OUTBOUND).iloc[-1]]
        self.total = len(self.frames)

    def film(self,f,raw,mat):
        board = np.full((H,W,3),BG,'uint8')
        overview = board[68:288,:]
        overview[:] = cv2.warpPerspective(raw,self.over@mat,(W,220),borderValue=BG)
        tags = [text(24,32,'Eastbound    /    One motorcycle across both survey lines',29,INK,bold=True),
                text(W-23,32,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm')]
        for p,where in zip(self.probes,['Left entry','Far exit']):
            a,b = pixels(self.over,[[p.x,p.median_y],[p.x,p.edge_y]])
            cv2.line(overview,tuple(a),tuple(b),GOLD,2,16)
            tags.append(text(int(a[0]),317,where,20,GOLD,'mm',True))
        trails(overview,self.over,self.seq,f,{self.tag:MINT})
        cur = self.seq[self.seq.source_frame.eq(f)]
        prev = self.before[self.before.source_frame.eq(f)]
        if len(cur):
            p = pixels(self.over,cur[['x','y']].values)[0]
            ring(overview,p,10,MINT)
        tags.append(text(W//2,317,'Survey lines mark the measured sections, not the camera boundaries',19,LIGHT,'mm'))
        cx,cy = self.cam.loc[f,['x','y']]
        scale = 2.57
        frame = window(cx-372/scale,cy-152/scale,scale)
        crop = cv2.warpPerspective(raw,frame@mat,(744,304),flags=cv2.INTER_CUBIC,borderValue=BG)
        for x,t,at,palette,title,color in [(0,self.before,prev,self.colors,'Original IDs',GOLD),
                (760,self.seq,cur,{self.tag:MINT},'Linked ID',MINT)]:
            pic = board[409:713,x:x+744]
            pic[:] = crop
            trails(pic,frame,t,f,palette,12)
            # Leave the source visible under the rings, including overlaps.
            mask = np.zeros(pic.shape[:2],np.uint8)
            for j,z in enumerate(at.itertuples()):
                pt = pixels(frame,[[z.x,z.y]])[0]
                cv2.circle(mask,tuple(pt),40+9*j,255,-1)
            cv2.copyTo(crop,mask,pic)
            detail = []
            for j,z in enumerate(at.itertuples()):
                pt = pixels(frame,[[z.x,z.y]])[0]
                shade = palette[z.track_id]
                ring(pic,pt,40+9*j,shade)
                detail.append(str(z.track_id))
            desc = '  +  '.join(detail) if detail else 'No observation'
            tone = palette[at.track_id.iloc[0]] if len(at)==1 else INK
            tags.extend([text(x+21,375,title,25,color,bold=True),text(x+721,375,desc,25,tone,'rm',True)])
        tags.append(text(23,748,'Identity over time',21,LIGHT))
        tags.append(text(W-24,748,f'{len(self.seq)} of {self.total} samples present    /    no positions drawn across gaps',
                         21,INK,'rm'))
        for t,c,height in [(self.before,self.colors,780),(self.seq,{self.tag:MINT},796)]:
            for _,p in t.groupby('part'):
                bins = (p.source_frame.to_numpy()[[0,-1]]-self.frames[0])/stride+[0,1]
                x0,x1 = np.rint(24+(W-48)*bins/self.total).astype(int)
                board[height-4:height+4,x0:x1] = c[p.track_id.iloc[0]]
        x = int(24+(W-48)*((f-self.frames[0])/stride+.5)/self.total)
        cv2.line(board,(x,769),(x,807),DARK,5)
        cv2.line(board,(x,769),(x,807),INK,2)
        titles(board,tags)
        return board


if __name__=='__main__':
    cv2.setNumThreads(2)
    folder = out/sys.argv[1]
    s = Rider(folder)
    preview = '--preview' in sys.argv
    picks = [s.frames[10],s.frames[17],s.frames[121],s.frames[164],s.frames[-4]]
    play(picks if preview else s.frames,s.clip,s.film,folder/'rider.mp4',preview)
