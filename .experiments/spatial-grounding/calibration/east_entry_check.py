"""Cross-check visual left-line passages against the frozen entry list. Read-only inputs."""
import sys

from playback_checks import src,matrices,np,pd,cv2,stride,FPS
from continuity_source import clips,images
from east_approach import section,INBOUND
from east_video import BG,DARK,GOLD,MINT,INK,LIGHT,titles,text,movie,window,clock
from playback import sub,fade,ink,composite,SHIFT

out = src.parent/'entry-audit'
gate = section(INBOUND).iloc[0]
W,H = 1200,502


def check():
    steps = next(clips('main')).frames
    marks = pd.read_csv(out/'visual-crossings.csv')
    data = pd.read_csv(src/'map'/'positions.csv',low_memory=False)
    entries = pd.read_csv(src/'entries.csv').set_index('track_id')
    if marks.matched_track_id.duplicated().any() or set(entries.index)-set(marks.matched_track_id):
        raise ValueError('Check independent passage matches')
    rows,excerpts = [],[]
    offset = 0
    for m in marks.itertuples():
        tag = m.matched_track_id
        pts = data[data.track_id.eq(tag)].sort_values('source_frame')
        after = pts[pts.x>=gate.x].iloc[0]
        f = steps[m.approx_sample]
        if tag in entries.index:
            status = 'counted'
            first = int(entries.loc[tag].upstream)
            last = first+stride
            pair = pts[pts.source_frame.between(first,last)]
            if (len(pair)!=2 or not pair.y.between(gate.edge_y,gate.median_y).all() or
                not pair.x.iloc[0]<=gate.x<=pair.x.iloc[-1]):
                raise ValueError('Invalid bracket')
        else:
            last = int(after.source_frame)
            head = pts[pts.source_frame<last]
            first = None if head.empty else int(head.source_frame.iloc[-1])
            if first is not None and last-first<=stride:
                raise ValueError('Inspect a different reason for the missed entry')
            status = 'first past line' if first is None else 'gap at line'
            begin = max(steps[0],min(first or last,f)-4*stride)
            end = min(steps[-1],max(f,last)+4*stride)
            excerpts.append((m,pts,status,begin,end,last))
        rows.append((tag,m.visual_cue,f,status,first,last,round(float(after.x-gate.x),1),
                     len(pts),round(offset/FPS,3) if status!='counted' else None))
        if status!='counted':
            offset += end-begin+1
    tab = pd.DataFrame(rows,columns=['track_id','visual_cue','review_frame','entry','before','after',
                                     'first_over_px','saved_samples','video_s'])
    tab['before'] = tab.before.astype('Int64')
    print(tab.groupby('entry').size())
    print('Video frames',offset)
    print(pd.crosstab(entries.outcome,entries.missing.gt(0)))
    return tab,excerpts


def render(excerpts):
    planes = matrices()
    # A constant viewport across all cases; no target-dependent camera motion.
    left,top = gate.x-114,65
    mat = window(left,top,2)
    y0,y1 = [round(2*(v-top)) for v in (gate.edge_y,gate.median_y)]
    x = round(2*(gate.x-left))
    job = movie(out/'missed-entries.mp4',W,H,1)
    try:
        for n,(m,t,status,lo,hi,after) in enumerate(excerpts,1):
            board = np.full((H,W,3),BG,np.uint8)
            desc = 'First recorded past the line' if status=='first past line' else 'Gap at the line'
            titles(board,[text(20,32,f'{n:02d} / {len(excerpts)}     {m.visual_cue}',24,INK,bold=True),
                          text(W-20,32,f'{clock(lo)}   to   {clock(hi)}',21,LIGHT,'rm'),
                          text(20,426,f'#{m.matched_track_id}    /    {desc}',25,INK,bold=True),
                          text(20,471,'Left eastbound entry',20,GOLD),text(308,471,'Recorded track',20,MINT),
                          text(W-20,471,f'First sample beyond the line: frame {after}',20,LIGHT,'rm')])
            stamps = {r.source_frame:np.array([r.x,r.y]) for r in t.itertuples()}
            for i,img in images(range(lo,hi+1)):
                a = board[66:386]
                a[:] = cv2.warpPerspective(img,mat@planes[i],(W,320),borderValue=BG)
                overlay = np.zeros((*a.shape[:2],4),np.uint8)
                cv2.line(overlay,(x,y0),(x,y1),ink(GOLD,.55),2,16)
                for y in (y0,y1):
                    cv2.line(overlay,(x-10,y),(x+10,y),ink(GOLD,1.),4,16)
                j = (i-lo)%stride
                f = i-j
                if f in stamps:
                    pt = stamps[f]
                    opacity = 1.
                    if f+stride in stamps:
                        pt = pt+(stamps[f+stride]-pt)*j/stride
                    else:
                        opacity = 1.-fade(j/stride)
                    p = tuple(sub((pt-[left,top])*2))
                    for tone,w in [(DARK,6),(MINT,3)]:
                        cv2.circle(overlay,p,23<<SHIFT,ink(tone,opacity),w,16,SHIFT)
                composite(a,overlay)
                job.stdin.write(board.tobytes())
            print('Excerpt',n,m.matched_track_id,flush=True)
    finally:
        job.stdin.close()
        if job.wait():
            raise IOError('Encoding failed')


if __name__=='__main__':
    cv2.setNumThreads(2)
    tab,excerpts = check()
    if '--report' in sys.argv:
        tab.to_csv(out/'passages.csv',index=False,mode='x')
    if '--film' in sys.argv:
        render(excerpts)
