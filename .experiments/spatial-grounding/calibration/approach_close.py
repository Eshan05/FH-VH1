"""Native-frame close-ups. Centre interpolation moves the crop, never a track observation."""
from collections import defaultdict
import sys
from approach_views import np,pd,cv2,base,FPS,S,T,stabilization,images,interp,save
from approach_paths import load
from approach_verify import border
from approach_video import BG,INK,SUBTLE,BAR,FILL,dashed
from road_draw import DARK,titles,text,movie

WIDTH,HEIGHT = 1560,912
LEFT,TOP,STEP = 460,84,258
PIC_W, PIC_H = 1080,240
NATIVE_W,NATIVE_H = 432,96
HALF = round(2*FPS)


def clips(k,ev,stride):
    result, shots = [],defaultdict(list)
    lines = border()
    for r in ev.itertuples():
        piece = k[k.piece.eq(r.piece)].sort_values('source_frame')
        f0 = (r.bracket_lo+r.bracket_hi)//2
        times = np.arange(f0-HALF,f0+HALF)
        if times.min()<piece.source_frame.min() or times.max()>piece.source_frame.max():
            raise ValueError('Insufficient continuous footage')
        idx = piece[piece.source_frame.eq(r.bracket_lo)].iloc[0]
        line = lines['paint' if r.basis=='paint' else (r.link,idx.map_part)]
        cam = np.interp(times,piece.source_frame,piece.x)
        mid = interp(line,cam)
        data = piece[piece.source_frame.between(times[0],times[-1])]
        if not data.source_frame.diff().dropna().eq(stride).all():
            raise ValueError('Gap inside crop')
        seq = data[data.map_part.eq(idx.map_part)&data.link.eq(r.link)&data.delta.notna()]
        result.append((r,f0,seq))
        for t,cx,cy in zip(times,cam,mid):
            if not np.isfinite(cy):
                cy = np.interp(cx,*line[np.argsort(line[:,0])].T)
            shots[t].append((r.track_id,cx,cy,line))
    return result,shots


def crop(raw,mat,cx,cy,boundary):
    x,y = cx-NATIVE_W/2,cy-NATIVE_H/2
    camera = np.array([[1.,0.,-x],[0.,1.,-y],[0.,0.,1.]])
    im = cv2.warpPerspective(raw,camera @ S @ T @ mat,(NATIVE_W,NATIVE_H))
    points = np.arange(round(x),round(x)+NATIVE_W)
    edge = interp(boundary,points)
    valid = np.isfinite(edge)
    uv = (np.column_stack([points[valid],edge[valid]])-[x,y])*PIC_W/NATIVE_W
    return im,np.int32(np.rint(uv[::3]))


def camera(im,line,paint):
    target = cv2.resize(im,(PIC_W,PIC_H),interpolation=cv2.INTER_CUBIC)
    overlay = target.copy()
    if len(line)>1:
        if paint:
            cv2.polylines(overlay,[line],False,DARK,4,16)
            cv2.polylines(overlay,[line],False,INK,2,16)
        else:
            dashed(overlay,line,DARK,11,5)
            dashed(overlay,line,INK,11,2)
    cv2.addWeighted(overlay,.58,target,.42,0,target)
    # The fixed notches identify the centre of the panning view, not y detections.
    xc = PIC_W//2
    for y,sgn in [(0,1),(PIC_H-1,-1)]:
        p = np.int32([[xc-11,y],[xc,y+sgn*13],[xc+11,y]])
        cv2.fillPoly(target,[p],DARK,lineType=16)
        cv2.fillPoly(target,[p+np.int32([0,-sgn*4])],INK,lineType=16)
    return target


def graph(img,seq,f0,at,y,r,labels,stride):
    x0,x1 = 123,426
    cy = y+145
    pos = lambda t: x0 + round((x1-x0)*(t-f0+HALF)/(2*HALF-1))
    east = r.link.endswith('-E')
    order = ['outer','median'] if east else ['median','outer']
    for j,label in enumerate(order):
        labels.append(text(25,cy-39+j*78,label.capitalize(),17,FILL[label]))
    cv2.line(img,(x0,cy),(x1,cy),(127,139,143),1,16)
    labels.append(text(25,cy,'Split',16,SUBTLE))
    cv2.line(img,(pos(at),cy-59),(pos(at),cy+59),SUBTLE,1,16)
    prev = None
    for p in seq.itertuples():
        q = (pos(p.source_frame),cy+round((-1 if east else 1)*np.clip(p.delta,-.4,.4)*145))
        if prev is not None and p.source_frame==stamp+stride:
            cv2.line(img,prev,q,INK if p.source_frame<=at else (94,104,107),2,16)
        shade = FILL[p.where] if p.source_frame<=at else (136,144,147)
        cv2.circle(img,q,4 if p.source_frame<=at else 2,shade,-1,16)
        prev,stamp = q,p.source_frame
    labels.extend([text(x0,cy+74,'-2 s',15,SUBTLE),text(x1,cy+74,'+2 s',15,SUBTLE,'rm'),
                   text((x0+x1)//2,cy+74,'Crossing',15,SUBTLE,'mm')])


def sheet(series,buffer,start,page,pages,flags,stride):
    paint = series[0][0].basis.startswith('paint')
    topic = 'Painted line' if paint else 'Inferred stream split'
    desc = 'Northwest inbound' if paint else 'Northwest outbound'
    img = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    labels = [text(24,39,topic,30,INK,bold=True),text(LEFT,40,desc,23,SUBTLE),
              text(WIDTH-24,39,f'{start/FPS:+.1f} s      /      Half speed      /      {page} of {pages}',22,INK,'rm')]
    for j,(event,mid,seq) in enumerate(series):
        y = TOP + STEP*j
        frame = mid+start
        idx = event.track_id
        pic,edge = buffer[idx,frame]
        img[y:y+PIC_H,LEFT:LEFT+PIC_W] = camera(pic,edge,paint)
        labels.extend([text(24,y+22,f'ID  {idx}',25,INK,bold=True),
                       text(425,y+22,f'Frame {frame}',17,SUBTLE,'rm'),
                       text(24,y+58,f'{event.before.capitalize()}   \u2192   {event.after.capitalize()}',
                            21,FILL[event.after],bold=True)])
        if idx in flags:
            labels.append(text(425,y+58,flags[idx],16,SUBTLE,'rm'))
        graph(img,seq,mid,frame,y,event,labels,stride)
        cv2.line(img,(20,y-9),(WIDTH-20,y-9),BAR,1)
    cv2.line(img,(20,HEIGHT-53),(WIDTH-20,HEIGHT-53),BAR,1)
    labels.extend([text(24,HEIGHT-27,'Observed centres at 5 Hz     /     Video at half speed',19,SUBTLE),
                   text(WIDTH-23,HEIGHT-27,'Paint crossing does not prove full clearance' if paint else
                        'Traffic streams are not marked lanes',19,INK,'rm')])
    titles(img,labels)
    return img


def render(preview):
    k,stride = load()
    events = pd.read_csv(base/'changes.csv')
    events = events[events.status.eq('sustained')].sort_values(['basis','bracket_lo'])
    checks = pd.read_csv(base/'silhouettes.csv')
    flags = {i:'Straddles line' for i,g in checks.groupby('track_id') if g.straddles.all()}
    groups = []
    for kind,ev in events.groupby(events.basis.str.startswith('paint'),sort=False):
        for first in range(0,len(ev),3):
            groups.append(ev.iloc[first:first+3])
    steps = [-50,0,47] if preview else range(-HALF,HALF)
    mats = stabilization()
    target = None if preview else movie(base/'trajectories.mp4',WIDTH,HEIGHT,2)
    try:
        for page,events in enumerate(groups,1):
            series,shots = clips(k,events,stride)
            buffer = {}
            stamps = {mid+s for _,mid,_ in series for s in steps}
            for f,raw in images(stamps):
                for idx,cx,cy,edge in shots[f]:
                    buffer[idx,f] = crop(raw,mats[f],cx,cy,edge)
            for t in steps:
                picture = sheet(series,buffer,t,page,len(groups),flags,stride)
                if preview:
                    save(base/f'turn-{page}-{t}.jpg',picture)
                else:
                    target.stdin.write(picture.tobytes())
            print('Group',page,'frames',len(steps),flush=True)
    finally:
        if target:
            target.stdin.close()
            if target.wait():
                raise IOError('Trajectory encoding failed')


if __name__=='__main__':
    cv2.setNumThreads(2)
    render('--preview' in sys.argv)
