"""Display the two time-transfer checks with their scored observation denominators."""
import sys
from approach_views import (np, pd, cv2, images, base, W, H, S, T, FPS, save)
from approach_video import BG, INK, BAR, SUBTLE, TEAL, AMBER, point, dashed
from approach_context_video import symbol,SHORT,SIDE
from approach_transfer import HERE,schedule,INDICES,STRIDE
from approach_verify import border
from road_draw import text,titles,movie

WIDTH,HEIGHT = 1600,1000


def bounds():
    paint = set(pd.read_csv(base/'cap.csv').link)
    for key,points in border().items():
        if key=='paint' or key[0] not in paint:
            yield np.int32(np.rint(points)),key=='paint'
    for _,p in pd.read_csv(base/'cap.csv').groupby(['link','part']):
        yield np.int32(np.rint(p[['x','split']].values)),True


def chart(im,labels,report):
    x0,x1 = 977,1566
    labels.extend([text(x0,563,'Clear visual checks',26,INK,bold=True),
                   text(x1,563,'3 frames in this clip',18,SUBTLE,'rm')])
    for j,(key,caption) in enumerate([('baseline','Original tracks'),('riders','With rider tracking'),
                                     ('support','With extra motion evidence')]):
        s = report[report.method.eq(key)].sum(numeric_only=True)
        y = 621+86*j
        labels.extend([text(x0,y,caption,21,INK),
                       text(x1,y,f'{s.agree} / {s.clear}',21,INK,'rm',True)])
        cv2.rectangle(im,(x0,y+24),(x1,y+33),BAR,-1)
        a = x0+round((x1-x0)*s.agree/s.clear)
        cv2.rectangle(im,(x0,y+24),(a,y+33),TEAL,-1)
    labels.extend([text(x0,876,f'{s.agree} agree',20,TEAL,bold=True),
                   text(x0+185,876,f'{s.withheld} withheld',20,INK),
                   text(x1,876,f'{s.missing} missing',20,INK,'rm'),
                   text(x0,920,'Same camera and road map for each method',18,SUBTLE)])


def shot(img,mat,f,g,curves,report,progress):
    plane = cv2.warpPerspective(img,S@T@mat,(W,H))
    over = plane.copy()
    for curve,solid in curves:
        if solid:
            cv2.polylines(over,[curve],False,INK,2,16)
        else:
            dashed(over,curve,INK,10,1)
    cv2.addWeighted(over,.65,plane,.35,0,plane)
    for r in g.itertuples():
        mark = SHORT if r.track_id>=20000 else (SIDE if r.fringe=='outer' else 'primary')
        symbol(plane,(round(r.x),round(r.y)),mark,r.side)
    frame = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    frame[114:464] = plane[32:382,:WIDTH]
    frame[568:925,:938] = plane[34:391,W-938:]
    for y in (69,511,958):
        cv2.line(frame,(0,y),(WIDTH,y),BAR,1)
    labels = [text(23,34,'Baner Road',30,INK,bold=True),
              text(224,35,'Time transfer',22,SUBTLE),
              text(605,35,'Median side',21,TEAL),text(823,35,'Outer side',21,AMBER),
              text(1028,35,'Unassigned',21,INK),
              text(1577,35,f'{f/FPS:05.1f} s     /     Frame {f}',22,INK,'rm',True),
              text(23,92,'NW inbound   \u2192',21,INK,bold=True),
              text(245,92,'Painted split',20,SUBTLE),
              text(23,487,'NW outbound   \u2190',21,INK,bold=True),
              text(245,487,'Inferred streams',20,SUBTLE),
              text(23,540,'SE outbound   \u2192',21,INK,bold=True),
              text(245,540,'Side only',20,SUBTLE),
              text(23,939,'SE inbound   \u2190',21,INK,bold=True),
              text(245,939,'Side only',20,SUBTLE),
              text(23,977,'Square: separate short track     /     Ring: outer-edge evidence',18,SUBTLE),
              text(1577,977,'Observed centres     /     5 samples per second',18,SUBTLE,'rm')]
    for x,side in [(584,'median'),(802,'outer'),(1007,'')]:
        point(frame,(x,35),side,2)
    chart(frame,labels,report)
    titles(frame,labels)
    cv2.line(frame,(0,HEIGHT-3),(round(progress*WIDTH),HEIGHT-3),TEAL,4)
    return frame


def run(preview):
    mats = {int(a[0]):a[3:].reshape(3,3) for a in pd.read_csv(HERE/'alignment.csv').to_numpy()}
    checks = pd.read_csv(HERE/'scores.csv')
    curves = list(bounds())
    target = None if preview else movie(base/'time-transfer.mp4',WIDTH,HEIGHT,STRIDE)
    try:
        for sec,seq in schedule().items():
            table = pd.read_csv(HERE/f'{sec}-support.csv')
            samples = table[table.link.notna()].fillna({'side':'','fringe':''})
            scores = checks[checks['clip'].eq(sec)]
            frames = [seq[i] for i in INDICES] if preview else seq
            for f,im in images(frames):
                g = samples[samples.source_frame.eq(f)]
                frame = shot(im,mats[f],f,g,curves,scores,(seq.index(f)+1)/len(seq))
                if preview:
                    save(HERE/f'review-{f}.jpg',frame)
                else:
                    target.stdin.write(frame.tobytes())
    finally:
        if target:
            target.stdin.close()
            if target.wait():
                raise IOError('Transfer video encoding failed')


if __name__=='__main__':
    cv2.setNumThreads(2)
    run('--preview' in sys.argv)
