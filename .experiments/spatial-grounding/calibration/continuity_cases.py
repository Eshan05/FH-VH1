"""Follow the original left-line cohort; never use evaluation marks for tracking."""
import sys
from continuity_source import cv2, np, pd, clips, primary, stride, out, images, save, window
from continuity_reviewed import trial
from continuity_film import ring, segmented, trails, W, H
from east_video import movie, clock, BG, INK, LIGHT, DARK, GOLD, MINT, titles, text, pixels, FPS

FAIL = (118, 151, 255)
LABELS = {'same':'Same ID', 'different':'Other ID', 'unlabelled':'Obscured', 'missing':'No match'}


def at_line(t,entries):
    q = entries[['track_id','upstream','last','outcome']].merge(
        t[['source_frame','track_id','x','y']],left_on=['upstream','track_id'],
        right_on=['source_frame','track_id'],validate='one_to_many')
    if len(q)!=len(entries) or q.track_id.duplicated().any():
        raise ValueError('A line crossing lost its timed observation')
    return q.drop(columns='source_frame')


def crosswalk(before,after,entries=None):
    # Match physical observations on the original upstream frame, not track
    # numbers. Multiple old labels may map to the same new crossing.
    b = at_line(before,pd.read_csv(out.parent/'entrants.csv'))
    a = at_line(after,pd.read_csv(trial/'entries.csv') if entries is None else entries)
    pairs = b.merge(a,on='upstream',suffixes=('_old','_new'))
    pairs['error_px'] = np.hypot(pairs.x_old-pairs.x_new,pairs.y_old-pairs.y_new)
    result = pairs[pairs.error_px.le(12)].copy()
    if (len(result)!=len(b) or result.track_id_old.duplicated().any() or
            set(result.track_id_new)!=set(a.track_id)):
        raise ValueError('Unmatched or ambiguous entry; review the line crossings')
    count = result.groupby('track_id_new').size()
    result['old_labels'] = result.track_id_new.map(count)
    return result.sort_values(['upstream','track_id_old']).reset_index(drop=True)


def cases(location=None):
    location = trial if location is None else location
    clip = next(clips('main'))
    old = clip.original()
    new = pd.read_csv(location/f'input-{primary}.csv',low_memory=False)
    ids = crosswalk(old,new,pd.read_csv(location/'entries.csv'))
    references = pd.read_csv(location/'landmarks.csv')
    checks = references[references.tol.eq(12)&references.group.eq('stops')].copy()
    checks['original'] = checks['case'].astype(int)
    start = ids[ids.outcome_old.eq('ends early')].sort_values('last_old')
    if set(start.track_id_old)!=set(checks.original):
        raise ValueError('Incomplete break review')
    study = []
    offset = 0
    for i,z in enumerate(start.itertuples(),1):
        marks = checks[checks.original.eq(z.track_id_old)].sort_values('index')
        if not marks.seed.eq(z.track_id_new).all() or not marks['index'].tolist()==[0,1,3,5]:
            raise ValueError('Checkpoint identity disagrees with the crossing')
        b = segmented(old[old.track_id.eq(z.track_id_old)&old.source_frame.ge(z.upstream)])
        a = segmented(new[new.track_id.eq(z.track_id_new)&new.source_frame.ge(z.upstream)])
        lo = max(z.upstream,z.last_old-10*stride)
        hi = min(clip.frames[-1],marks.frame.max()+3*stride)
        frames = list(range(lo,hi+1,stride))
        visible = marks[marks['index'].ne(0)&marks.status.ne('unlabelled')]
        chapter = dict(number=i,start_s=offset*stride/FPS,offset=offset,samples=len(frames),
                       first=lo,last=hi,original=z.track_id_old,reviewed=z.track_id_new,
                       observed=visible.status.eq('same').sum(),visible=len(visible),
                       gap_free=visible.continuous.sum(),appearance=marks.kind.iloc[0])
        # Interpolate the framing between hard-to-find landmarks only. No
        # interpolated location is shown or sent to the trajectory exporter.
        lead = b[b.source_frame.lt(marks.frame.min())][['source_frame','x','y']]
        guide = pd.concat([lead.rename(columns={'source_frame':'frame'}),
                         marks[['frame','x','y']].dropna()]).sort_values('frame')
        cam = pd.DataFrame({c:np.interp(frames,guide.frame,guide[c]) for c in ['x','y']},
                           index=frames).rolling(3,center=True,min_periods=1).mean()
        study.append((chapter,frames,z,marks,cam,b,a))
        offset += len(frames)
    return clip,ids,study


def render(f,raw,mat,scene,total):
    chapter,_,z,marks,cam,b,a = scene
    board = np.full((H,W,3),BG,'uint8')
    name = chapter['appearance'].split(' (')[0]
    name = name.replace('tailgating','behind')
    if b.class_name.iloc[0]=='motorcycle':
        name = 'Motorcycle: '+name
    name = name[0].upper()+name[1:]
    tags = [text(22,32,f"{chapter['number']:02d}  /  {total}       {name}",27,INK,bold=True),
            text(W-23,32,f'Baner Road    /    {clock(f)}    /    Frame {f}',21,LIGHT,'rm')]
    over = window(0,-10,.81)
    wide = board[67:274]
    wide[:] = cv2.warpPerspective(raw,over@mat,(W,len(wide)),borderValue=BG)
    cx,cy = cam.loc[f]
    mag = 2.45
    cropbox = window(cx-372/mag,cy-152/mag,mag)
    rawcrop = cv2.warpPerspective(raw,cropbox@mat,(744,304),flags=cv2.INTER_CUBIC,borderValue=BG)
    l,r = pixels(over@np.linalg.inv(cropbox),[[0,0],[743,303]])
    cv2.rectangle(wide,tuple(l),tuple(r),DARK,4,16)
    cv2.rectangle(wide,tuple(l),tuple(r),INK,2,16)
    for x,track,label,color in [(0,b,'Original entry',GOLD),(760,a,'Reviewed entry',MINT)]:
        ident = int(track.track_id.iloc[0])
        pic = board[344:648,x:x+744]
        pic[:] = rawcrop
        trails(pic,cropbox,track,f,{ident:color},12)
        cur = track[track.source_frame.eq(f)]
        desc,tone = 'ID absent',LIGHT
        if len(cur)==1:
            v = cur.iloc[0]
            p = pixels(cropbox,[[v.x,v.y]])[0]
            if not (0<=p[0]<744 and 0<=p[1]<304):
                raise ValueError(f'{ident} outside crop at {f}')
            mask = np.zeros(pic.shape[:2],np.uint8)
            radius = 40 if v.class_name=='motorcycle' else 63
            cv2.circle(mask,tuple(p),radius,255,-1)
            cv2.copyTo(rawcrop,mask,pic)
            ring(pic,p,radius,color)
            desc = 'Fresh detection' if v.get('source')=='detector' else 'Observed'
            if v.get('stage')=='series':
                desc = 'Cached detection'
            elif v.get('stage')=='views':
                desc = 'Multi-view detection'
            tone = color
        tags += [text(x+22,308,f'{label}    #{ident}',25,color,bold=True),
                 text(x+722,308,desc,22,tone,'rm')]
    elapsed = (f-z.last_old)/FPS
    txt = 'Last original sample' if f==z.last_old else f'{elapsed:+.1f} s from last original sample'
    tags.append(text(23,686,txt,22,INK,bold=True))
    extra = f'{z.old_labels} original labels on one entry' if z.old_labels>1 else 'Same source frame on both sides'
    tags.append(text(W-23,686,extra+'     /     No positions interpolated',20,LIGHT,'rm'))
    tags.extend(checkpoint_labels(board,marks,f))
    titles(board,tags)
    return board


def checkpoint_labels(board,marks,f):
    tags = []
    for j,r in enumerate(marks.iloc[1:].itertuples()):
        left = 24+j*492
        seen = f>=r.frame
        tone = (MINT if r.status=='same' else LIGHT if r.status=='unlabelled' else FAIL) if seen else LIGHT
        desc = LABELS[r.status] if seen else 'Pending'
        if seen and r.status=='same':
            desc += '  /  continuous' if r.continuous else '  /  gaps'
        board[721:724,left:left+463] = tone if seen else (60,57,49)
        tags += [text(left,764,f'+{r.index} s',23,INK,bold=True),
                 text(left+454,764,desc,22,tone,'rm',True)]
    return tags


def run(preview):
    clip,ids,study = cases()
    dest = trial/'cases.mp4'
    job = None if preview else movie(dest,W,H,stride)
    try:
        for scene in study:
            chapter,frames,z,marks = scene[:4]
            if preview:
                frames = [z.last_old,marks.frame.iloc[1],frames[-1]]
            for f,img in images(frames):
                board = render(f,img,clip.matrix(f),scene,len(study))
                if preview:
                    if f==marks.frame.iloc[1]:
                        save(trial/f'case-{z.track_id_old}.jpg',board)
                else:
                    job.stdin.write(board.tobytes())
            print(chapter['number'],z.track_id_old,'->',z.track_id_new,chapter['observed'],
                  'of',chapter['visible'],flush=True)
    finally:
        if job:
            job.stdin.close()
            if job.wait():
                raise RuntimeError('Video encoding failed')
    if not preview:
        if (trial/'crosswalk.csv').exists():
            pd.testing.assert_frame_equal(ids,pd.read_csv(trial/'crosswalk.csv'),atol=1e-7,rtol=0)
        else:
            ids.to_csv(trial/'crosswalk.csv',index=False)
        pd.DataFrame([s[0] for s in study]).to_csv(trial/'chapters.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--traffic' in sys.argv:
        trial = out/'traffic'
    elif '--result' in sys.argv:
        trial = out/'result'
    run('--preview' in sys.argv)
