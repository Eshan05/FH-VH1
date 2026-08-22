"""Playback ablation. A pixel transition is not an ID error or a flicker score."""
import sys
from playback import (cv2, np, pd, Road, src, dest, positions, select, MINT, BLUE, GOLD, line, stride, FPS, pixels)
from continuity_overview import Overlay, W


def colour(r):
    return MINT if pd.notna(r.outcome) else BLUE


def old_plot(display,overlay,f):
    chart = display.base.copy()
    overlay.draw(chart,f,colour,13,True)
    for pts in display.groups[f]:
        line(chart,pts,GOLD,4)
        for xy in pts[[0,-1]]:
            cv2.circle(chart,tuple(xy),4,GOLD,-1,16)
    return chart


def gray(pic):
    return cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)


def charts(file,n):
    cap = cv2.VideoCapture(str(file))
    try:
        for _ in range(n):
            ok,frame = cap.read()
            if not ok or frame.shape!=(1000,W,3):
                raise IOError(file)
            yield gray(frame[629:867])
        if cap.read()[0]:
            raise ValueError('Unexpected extra video frames')
    finally:
        cap.release()


def record(base,stream,level,name,f,img,last,rows):
    # Measure the size of large map changes and the loss of bright ink
    # back to the bare map. Dim pixels are reported, not counted as hidden.
    level_name = (stream,level,name)
    bright = cv2.subtract(img,base)
    if level_name in last:
        old,old_bright = last[level_name]
        delta = cv2.absdiff(img,old)
        rows.append((*level_name,f,int((delta>=40).sum()),int((delta>=80).sum()),
                     int(((old_bright>=70)&(bright<20)).sum()),
                     int((bright>=70).sum()),int((bright>=25).sum())))
    last[level_name] = img,bright


def experiment(name='road'):
    dest_file = dest/(name+'-transitions.csv')
    if dest_file.exists():
        raise FileExistsError(dest_file)
    cv2.setNumThreads(2)
    display = Road()
    old = display.old
    base = gray(old.base)
    context = Overlay(select(positions(),'map'),old.geo,W,len(base))
    rows,last = [],{}
    frames = old.c.frames
    previous = charts(src/'road.mp4',len(frames))
    current = charts(dest/(name+'.mp4'),frames[-1]-frames[0]+1)
    for n,after in enumerate(current):
        f = frames[0]+n
        if n%stride==0:
            before = next(previous)
            if name=='road':
                for label,pic in [('original',old_plot(old,old.allmap,f)),('context',old_plot(old,context,f)),
                                  ('controls',display.chart(f,0))]:
                    record(base,'uncompressed','sample',label,f,gray(pic),last,rows)
            for label,pic in [('original',before),(name,after)]:
                record(base,'encoded','sample',label,f,pic,last,rows)
        for label,pic in [('original',before),(name,after)]:
            record(base,'encoded','native',label,f,pic,last,rows)
    if next(previous,None) is not None:
        raise ValueError('Source mismatch')
    out = pd.DataFrame(rows,columns='source clock display frame step40 step80 clear bright lit'.split())
    out.to_csv(dest_file,index=False,mode='x')
    for k,a in out.groupby(['source','clock','display']):
        print(*k,len(a),'step40/step80/clear (p95; max) and bright/lit (medians)',
              a[['step40','step80','clear']].quantile([.95,1.]).round().astype(int).values.tolist(),
              a[['bright','lit']].median().astype(int).to_list())
    print(out.query("source=='encoded' and clock=='sample' and display=='original'").nlargest(5,'clear').to_string(index=False))


def decode(name,count,w,h):
    cap = cv2.VideoCapture(str(dest/(name+'.mp4')))
    try:
        if not cap.isOpened() or abs(cap.get(5)-FPS)>.0001:
            raise ValueError(f'Check the fps for {name}')
        for j in range(count):
            ok,im = cap.read()
            if not ok or im.shape!=(h,w,3) or im[::12,::12].std()<10:
                raise ValueError(f'Bad {name} image at {j}')
            yield j,im
        if cap.read()[0]:
            raise ValueError('Unexpected extra frames')
        print(name,count,'decoded')
    finally:
        cap.release()


def inspect():
    from playback_compare import SCENES
    cv2.setNumThreads(2)
    old = Road().old
    a = pd.read_csv(dest/'anchor-arc.csv')
    data = positions()
    lookup = {(r.source_frame,r.track_id):r.Index for r in data.itertuples()}
    for r in a.itertuples():
        data.loc[lookup[r.frame,r.tag],['x','y']] = [r.ax,r.ay]
    checks,seen = {},{}
    for panel,view,y in [('left',old.close,62),('entry',old.whole,335),('map',old.geo,629)]:
        t = select(data,panel)
        checks[panel] = {f:pixels(view,g[['x','y']].values)+[0,y] for f,g in
                         t[t.current].groupby('source_frame')}
        seen[panel] = [0,0]
    # Codec sanity check only: look for blue/mint chroma close to the
    # expected printed centres, not for evidence of tracking correctness.
    n = old.c.frames[-1]-old.c.frames[0]+1
    for j,im in decode('stable',n,W,1000):
        if j%stride:
            continue
        for panel,times in checks.items():
            for x,y in times.get(old.c.frames[0]+j,[]):
                b,g,r = cv2.split(im[y-3:y+4,x-3:x+4])
                seen[panel][0] += int(cv2.subtract(cv2.min(b,g),r).max()>=35)
                seen[panel][1] += 1
    print('Near expected centres, coloured / total:',seen)
    total = pd.read_csv(src/'chapters.csv').samples.sum()*stride
    for name,count,w,h in [('road',n,W,1000),('queues',n,W,900),('cases',total,1504,820)]:
        for j,im in decode(name,count,w,h):
            pass
    # Compare each edit's start, interior and end against both video files.
    before = cv2.VideoCapture(str(src/'road.mp4'))
    after = cv2.VideoCapture(str(dest/'stable.mp4'))
    start,count,probes = old.c.frames[0],0,{}
    for lo,hi,x,m,*_ in SCENES:
        for i in [0,(hi-lo)//2,hi-lo-1]:
            probes[count+i] = lo-start+i,x,m
        count += hi-lo
    errors = []
    try:
        for j,im in decode('compare',count,1568,540):
            if j not in probes:
                continue
            frame,x,m = probes[j]
            for cap,index,left in [(before,frame//stride,10),(after,frame,790)]:
                cap.set(1,index)
                ok,z = cap.read()
                if not ok:
                    raise IOError(index)
                for y,h,top,start_x in [(59,199,74,x),(269,196,671,m)]:
                    reference = z[top:top+h,start_x:start_x+768]
                    errors.append(cv2.absdiff(im[y:y+h,left:left+768],reference).mean())
    finally:
        before.release()
        after.release()
    print('Matched crops',len(errors),'maximum mean channel difference',max(errors))
    if max(errors)>5:
        raise ValueError('Comparison does not match its inputs')


if __name__=='__main__':
    if '--verify' in sys.argv:
        inspect()
    else:
        experiment(*sys.argv[1:])
