"""Six short case studies: queue restarts, a sign, and the remaining unresolved end."""
import sys
from continuity_source import pd, np, cv2, out, clips, stride, images, save, window, primary
from continuity_film import camera, ring, trails, segmented, SOFT
from continuity_reviewed import trial as prior
from continuity_traffic import trial as final
from east_video import movie, clock, pixels, titles, text, DARK, GOLD, MINT, LILAC, BG, INK, LIGHT, FPS

W,H = 1504,846
HEADS = {'traffic order':'Reappearing between the same two cars',
         'stopped restart':'Restart after a stop',
         'tail':'Stationary at the end of the clip',
         'unresolved':'No confirmed return'}
DESCRIPTIONS = {'traffic order':'The preceding and following cars stay in order.',
                'stopped restart':'The vehicle is visible moving on both sides of the stop.',
                'tail':'Saved detections agree while the vehicle is stopped.',
                'unresolved':'An obstruction hides part of the vehicle.'}


def episodes(root):
    c = next(clips('main'))
    after = pd.read_csv(root/f'input-{primary}.csv',low_memory=False)
    before = pd.read_csv(prior/f'input-{primary}.csv',low_memory=False)
    joins = pd.read_csv(final/'links.csv')
    stops = pd.read_csv(out/'departure/decisions.csv')
    entries = pd.read_csv(root/'entries.csv')
    actions = [tuple(z) for z in joins[joins['clip'].eq(c.name)][['a','b','end','start','reason']].values]
    actions.extend((z.a,z.a,z.end,z.start,'tail')
                  for z in stops[stops.kind.eq('tail')&stops.selected&stops['clip'].eq(c.name)].itertuples())
    actions.extend((z.track_id,z.track_id,z.last,c.frames[-1],'unresolved')
                  for z in entries[entries.outcome.str.startswith('ends')].itertuples())
    result = []
    offset = 0
    for i,(a,b,end,start,reason) in enumerate(actions,1):
        seq = after[after.track_id==a]
        if not len(seq) or (a!=b and after.track_id.eq(b).any()):
            raise ValueError('Wrong release for the requested links')
        lo = max(end-stride*14,seq.source_frame.min())
        hi = min(c.frames[-1],start+stride*14)
        frames = list(range(lo,hi+1,stride))
        group = before[before.track_id.isin([a,b])]
        keep = segmented(seq[seq.source_frame.between(lo,hi)])
        was = segmented(group[group.source_frame.between(lo,hi)])
        if keep.source_frame.duplicated().any() or was.source_frame.duplicated().any():
            raise ValueError('Multiple positions at one time')
        chapter = dict(number=i,start_s=offset*stride/FPS,offset=offset,samples=len(frames),first=lo,
                      last=hi,earlier=a,later=b,end=end,start=start,reason=reason,
                      offered=len(keep),before=len(was))
        result.append((chapter,frames,was,keep,camera(keep,frames)))
        offset += len(frames)
    return c,result


def draw(scene,i,raw,mat,count):
    z,frames,was,keep,centres = scene
    f = frames[i]
    a,b,why = z['earlier'],z['later'],z['reason']
    label = HEADS[why]
    color = MINT if why!='unresolved' else GOLD
    board = np.full((H,W,3),BG,np.uint8)
    tags = [text(23,31,f"{z['number']:02d} / {count:02d}       {label}",28,INK,bold=True),
            text(W-24,31,f'Baner Road      /      {clock(f)}      /      Frame {f}',22,LIGHT,'rm')]
    overview = board[65:257]
    over = window(0,-8,.725)
    overview[:] = cv2.warpPerspective(raw,over@mat,(W,len(overview)),borderValue=BG)
    cx,cy = centres.loc[f]
    scale = 2.7
    crop = window(cx-404/scale,cy-192/scale,scale)
    corners = pixels(over@np.linalg.inv(crop),[[0,0],[807,383]])
    for shade,size in [(DARK,5),(INK,2)]:
        cv2.rectangle(overview,tuple(corners[0]),tuple(corners[1]),shade,size,16)
    pic = board[283:667,:808]
    original = cv2.warpPerspective(raw,crop@mat,(808,384),flags=cv2.INTER_CUBIC,borderValue=BG)
    pic[:] = original
    current = keep[keep.source_frame.eq(f)]
    label,detail = 'No position','The map leaves this sample blank.'
    tone = LIGHT
    if len(current):
        r = current.iloc[0]
        tone = color
        trails(pic,crop,keep,f,{a:color},11)
        mark = pixels(crop,[[r.x,r.y]])[0]
        radius = 44 if r.class_name=='motorcycle' else 73
        if not all(radius<=u<l-radius for u,l in zip(mark,(808,384))):
            raise ValueError('Subject out of the crop')
        mask = np.zeros(pic.shape[:2],np.uint8)
        cv2.circle(mask,tuple(mark),radius,255,-1)
        cv2.copyTo(original,mask,pic)
        ring(pic,mark,radius,tone)
        label = f'Track #{a}'
        detail = ('Tracker observation' if r.source=='tracker' else
                  'Repeated detector evidence' if r.stage=='series' else
                  'Two views confirm this position' if r.stage=='views' else 'Detector and motion agree')
    old = f'#{a}    /    #{b}' if a!=b else f'#{a}'
    summary = f'{len(keep)} of {len(frames)} positions in this shot'
    tags.extend([text(848,311,'Before this pass',21,LIGHT),
                 text(848,359,old,30,GOLD,bold=True),
                 text(848,437,label,33,tone,bold=True),text(848,485,detail,23,INK),
                 text(848,585,DESCRIPTIONS[why],21,LIGHT),text(848,634,summary,23,INK,bold=True)])
    # A coloured bar means a point exists at that exact time, regardless
    # of identity. Two fragments which have been linked still show a gap.
    x,w = 214,W-214-26
    for series,y,caption in [(was,727,'Previous IDs'),(keep,793,'Current ID')]:
        tags.append(text(25,y,caption,23,INK,bold=True))
        board[y-9:y+9,x:x+w] = SOFT
        for p in series.itertuples():
            idx = (p.source_frame-frames[0])//stride
            shade = color if series is keep else GOLD if p.track_id==a else LILAC
            start,stop = np.rint(x+w*np.array([idx,idx+1])/len(frames)).astype(int)
            board[y-9:y+9,start:stop] = shade
    px = round(x+w*(i+.5)/len(frames))
    cv2.line(board,(px,697),(px,819),DARK,6)
    cv2.line(board,(px,697),(px,819),INK,2)
    titles(board,tags)
    return board


def run(root,preview):
    c,scenes = episodes(root)
    job = None if preview else movie(root/'stops.mp4',W,H,stride)
    try:
        for scene in scenes:
            z,frames = scene[:2]
            for f,img in images([z['start']] if preview else frames):
                board = draw(scene,frames.index(f),img,c.matrix(f),len(scenes))
                if preview:
                    save(root/f"stop-{z['earlier']}.jpg",board)
                else:
                    job.stdin.write(board.tobytes())
            print(z['number'],z['reason'],z['earlier'],z['later'],flush=True)
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Video encoding failed')
    if not preview:
        pd.DataFrame([s[0] for s in scenes]).to_csv(root/'stops.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    run(out/sys.argv[1],'--preview' in sys.argv)
