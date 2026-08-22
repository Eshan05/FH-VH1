"""Render the local replay from the CSV and GeoJSON deliverables, not hidden state."""
import sys

from register import pair,side
from road_draw import (BG, DARK, LIGHT, INK, GOLD, TURNS, LANES, W,H,STRIP, View, T,
                       np, cv2, pd, out, images, movie, line, text, titles, pixels, FPS)

TOP = 88
BAR = 66
FOOT = 52
HEIGHT = TOP + H + BAR + STRIP + FOOT


def base_map(view):
    layer = cv2.imread(str(out/'crossing-base.png'), 0)
    if layer is None:
        raise FileNotFoundError('Run road_review.py first')
    canvas = np.full((H,W,3), BG, np.uint8)
    canvas = cv2.addWeighted(canvas,1.,cv2.cvtColor(layer,cv2.COLOR_GRAY2BGR),.25,0)
    for _,_,spine in pair+[side]:
        line(canvas, pixels(view.map,spine), (123,127,115),2,False)
    for props,xy in view.features:
        if props['role']=='desire line' and props['counted']:
            p = pixels(view.map,xy)
            color = TURNS[props['movement']]
            faint = tuple(int(c*.65) for c in color)
            line(canvas,p,faint,3,False)
            j = np.where(np.linalg.norm(p-p[-1],axis=1)>21)[0]
            if len(j):
                cv2.arrowedLine(canvas,p[j[-1]],p[-1],faint,3,16,tipLength=.5)
    arrow = view.map[:2,1] / np.linalg.norm(view.map[:2,1])
    origin = np.array([38,40])
    cv2.arrowedLine(canvas,origin,tuple(np.int32(origin+arrow*35)),INK,2,16,tipLength=.32)
    metre = np.linalg.norm(view.map[:2,1])
    cv2.line(canvas,(W-135,H-30),(W-135+round(10*metre),H-30),INK,3,16)
    titles(canvas,[text(*np.int32(origin+arrow*54),'N',19,INK,'mm',True),
                   text(W-82,H-54,'10 m est.',17,INK,'mm')])
    return canvas


def panel(view, stamp, raw, base):
    sheet = np.full((HEIGHT,2*W,3),BG,np.uint8)
    source, mapview = sheet[TOP:TOP+H,:W],sheet[TOP:TOP+H,W:]
    source[:] = cv2.warpPerspective(raw, view.cam @ view.mats[stamp],(W,H))
    mapview[:] = base
    # Trails use the same geodetic samples on the map and the registered footage.
    for e in view.cross(stamp).itertuples():
        g = view.tracks
        points = g[g.path_id.eq(e.path_id) & g.source_frame.between(
            max(e.first_frame,stamp-10*view.stride),stamp)][['east','north']].to_numpy()
        color = TURNS[e.movement]
        for surface, mat in [(source,view.cam @ np.linalg.inv(T)), (mapview,view.map)]:
            p = pixels(mat,points)
            if len(p)>1:
                line(surface,p,color,2)
            cv2.circle(surface,p[-1],7,DARK,-1,16)
            cv2.circle(surface,p[-1],5,color,-1,16)
    band = view.strip_view(stamp,raw)
    selected = view.decorate(band,stamp,'road')
    sheet[TOP+H+BAR:TOP+H+BAR+STRIP] = band
    t = (stamp-view.frames[0])/FPS
    completed = view.moves[view.moves.last_frame.le(stamp)].movement
    labels = [
        text(26,27,'BANER ROAD     /     INTERSECTION',20,INK,bold=True),
        text(26,61,'Observed crossings',22,LIGHT),
        text(W-28,44,f'{t:04.1f} s     /     {view.duration:.0f} s',25,INK,'rm',True),
        text(W+25,27,'ROAD MAP    /    COMPLETED CROSSINGS',20,INK,bold=True),
        text(W+25,61,'Through  '+str(completed.eq('through').sum()),23,TURNS['through'],bold=True),
        text(W+219,61,'Left  '+str(completed.eq('left').sum()),23,TURNS['left'],bold=True),
        text(W+355,61,'Right  '+str(completed.eq('right').sum()),23,TURNS['right'],bold=True),
        text(2*W-25,61,f'{view.route_count} observed routes',20,LIGHT,'rm')]
    y = TOP+H+BAR//2
    labels.append(text(26,y,f'{view.link_name} INBOUND',21,INK,bold=True))
    for x, lane in [(243,'outer'),(560,'median')]:
        r = view.counts.loc[stamp,lane]
        labels.append(text(x,y,lane.title()+'   '+str(int(r.centres))+' centres',23,LANES[lane],bold=True))
    status = 'No slow group' if not len(selected) else 'Slow traffic   /   centre-to-centre'
    if selected.trailing_ids.notna().any():
        status = 'Slow traffic   /   includes a trailing speed estimate'
    labels.append(text(2*W-26,y,status,23,GOLD if len(selected) else LIGHT,'rm',True))
    labels.extend([text(26,HEIGHT-28,f"Experimental height: {view.scale['road']:.1f} m    /    Lane dots show assigned centres only",19,LIGHT),
                   text(2*W-26,HEIGHT-28,'Roads: OpenStreetMap contributors',18,LIGHT,'rm')])
    titles(sheet,labels)
    cv2.line(sheet,(0,HEIGHT-3),(int(2*W*(t+view.stride/FPS)/view.duration),HEIGHT-3),TURNS['through'],4,16)
    return sheet


def compare(view, stamp, raw):
    models = [('relative','Relative height'), ('road','Road fit'), ('terrain','Terrain assumption')]
    sheet = np.full((3*(STRIP+56)+64,W*2,3),BG,np.uint8)
    strip = view.strip_view(stamp,raw)
    labels = []
    for j,(model, name) in enumerate(models):
        y = (STRIP+56)*j
        part = strip.copy()
        selection = view.decorate(part, stamp, model, False)
        sheet[y+56:y+56+STRIP] = part
        desc = 'No slow group'
        if len(selection):
            desc = 'Longest span   /   ' + str(int(selection.loc[selection.span_m.idxmax()].vehicles))
            desc += f' vehicles     {selection.span_m.max():.1f} m'
        labels.append(text(25,y+27,f'{name}    /    {view.scale[model]:.1f} m',26,INK,bold=True))
        labels.append(text(2*W-25,y+27,desc,24,GOLD if len(selection) else LIGHT,'rm',True))
    y = sheet.shape[0]-34
    labels.extend([text(25,y,'Same video, different scale    /    Centre spans, not bumper-to-bumper lengths',22,LIGHT),
                   text(2*W-25,y, f'Frame  {stamp}',22,INK,'rm',True)])
    titles(sheet,labels)
    return sheet


def render(preview):
    view = View()
    base = base_map(view)
    count = view.groups.query("model == 'road'").groupby('source_frame').size()
    peak = view.groups.loc[view.groups.groupby('model').span_m.idxmax()]
    sample_frames = [view.frames[i] for i in (0,30,64,85,149)] + [count.idxmax(), *peak.source_frame]
    selected = sorted(set(sample_frames)) if preview else view.frames
    focus = int(peak[peak.model=='road'].source_frame.iloc[0])
    window = [f for f in view.frames if -5*FPS <= f-focus <= 4*FPS]
    streams = {}
    if not preview:
        for name in ('l4-replay','l4-heights'):
            if (out/f'{name}.mp4').exists():
                raise FileExistsError(name)
    try:
        for stamp, raw in images(selected):
            sheets = {'l4-replay':panel(view,stamp,raw,base)}
            if stamp in window:
                sheets['l4-heights'] = compare(view, stamp,raw)
            for name, frame in sheets.items():
                if preview:
                    if not cv2.imwrite(str(out/f'{name}-{stamp}.jpg'),frame):
                        raise IOError(stamp)
                else:
                    if name not in streams:
                        streams[name] = movie(out/f'{name}.mp4',frame.shape[1],frame.shape[0],view.stride)
                    streams[name].stdin.write(frame.tobytes())
    finally:
        for stream in streams.values():
            stream.stdin.close()
        codes = [s.wait() for s in streams.values()]
        if any(codes):
            raise IOError(codes)
    print('Source samples:',len(selected),'height comparison frames:',len(window),'preview:',preview)


if __name__ == '__main__':
    cv2.setNumThreads(3)
    render('--preview' in sys.argv)
