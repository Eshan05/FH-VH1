"""Separate, time-indexed views of the held-out movement checks and the returns."""
from functools import lru_cache
import sys

from junction_video import (W,H,TOP,VH,RATE,COLORS,TEAL,ORANGE,SKY,GOLD,INK,
                            np,pd,cv2,save,images,movie,frame_transform,
                            scene,blend_mat,from_frame,turn_name,dashboard)
from junction_transfer import stress,extra,returns,stride,alignment
from junction_views import dest


@lru_cache(maxsize=6)
def data(folder,clip):
    src = pd.read_csv(folder/f'input-{clip}.csv')
    meta = pd.read_csv(dest/'additional.csv')
    return src,meta[meta['clip'].eq(clip)]


def source(row,src,pad):
    return src[src.piece.eq(row.piece)&src.source_frame.between(
        row.entry_frame-pad*stride,row.exit_frame+pad*stride)].sort_values('source_frame')


def selection(clip,folder,only_returns):
    k,events = data(folder,clip)
    first,last = k.source_frame.min(),k.source_frame.max()
    if only_returns:
        events = events[events.same_arm & events.passes_return_test.eq(True)]
        if not len(events):
            return None
    traces = []
    for r in events.itertuples():
        colour = COLORS[turn_name(r.origin,r.destination)]
        if only_returns:
            colour = (TEAL,GOLD,SKY,ORANGE)[len(traces)%4]
        traces.append(from_frame(source(r,k,5 if only_returns else 3),colour))
    if only_returns:
        pts = np.vstack([t.xy for t in traces])
        first,last = min(t.time[0] for t in traces),max(t.time[-1] for t in traces)
        mid = (pts.min(axis=0)+pts.max(axis=0))/2
        dx,dy = np.ptp(pts,axis=0)
        width = max(dx+196,(dy+142)*W/VH,575)
        mat = frame_transform(*mid,width)
    else:
        mat = frame_transform(1820,164,1136)
    return clip,folder,first,last,events,traces,mat,only_returns


def shot(spec,raw,mats,f):
    clip,folder,first,last,events,traces,mat,only_returns = spec
    im = scene(raw,blend_mat(mats,f,first),mat)
    for tr in traces:
        tr.render(im[TOP:TOP+VH],f,mat,only_returns)
    if only_returns:
        desc = 'Two riders' if len(traces)==2 else 'Separate clip'
        status = 'NW inbound to NW outbound'
        entries = []
        for t in traces:
            name = 'Entering'
            if f<t.time[0]:
                name = 'Approaching'
            elif f>t.time[-1]:
                name = 'Exited'
            elif f>=t.time[np.argmax(t.xy[:,0])]:
                name = 'Returning'
            entries.append((f'Track {t.track}',name,t.color))
        entries.append(('Map evidence','Same-arm return',INK))
        dashboard(im,'U-turn    /    '+desc,status,f,entries)
    else:
        h = events[events.exit_frame<=f]
        moves = [turn_name(r.origin,r.destination) for r in h.itertuples()]
        title = 'Separate time check' if folder==extra else 'Side-road stress check'
        stats = [('Through',moves.count('through'),COLORS['through']),
                 ('Left',moves.count('left'),COLORS['left']),
                 ('Right',moves.count('right'),COLORS['right']),
                 ('U-turn',moves.count('returning'),GOLD)]
        dashboard(im,title,f'Clip {clip} s     /     Source time',f,
                  [(name,str(n),c) for name,n,c in stats]+[('Completed',str(len(h)),INK)])
    return im


def render(preview):
    jobs = {'time-transfer':[selection(i,folder,False) for i,folder in [(110,extra),(245,extra),(220,stress)]],
            'u-turns':[selection(i,folder,True) for i,folder in [(220,stress),(0,returns),(68,returns)]]}
    for name,group in jobs.items():
        group = [spec for spec in group if spec is not None]
        if not group:
            raise ValueError('No qualifying paths')
        target = dest/(name+'.mp4')
        enc = None if preview else movie(target,W,H,RATE)
        records = []
        count = 0
        try:
            for spec in group:
                clip,folder,start,stop,*_ = spec
                mats = alignment(folder)
                if preview:
                    f = (start+stop)//2
                    im = shot(spec,next(images([f]))[1],mats,f)
                    save(dest/f'{name}-{clip}.jpg',im)
                    continue
                n = count
                for f,raw in images(range(start,stop+1,RATE)):
                    enc.stdin.write(shot(spec,raw,mats,f).tobytes())
                    count += 1
                records.append([clip,start,f,n,count-n])
                print(name,clip,n,count-n,flush=True)
        finally:
            if enc:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError(name)
        if records:
            pd.DataFrame(records,columns='clip first last offset frames'.split()).to_csv(
                dest/f'{name}.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    render('--preview' in sys.argv)
