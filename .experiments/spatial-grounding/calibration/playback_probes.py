"""Review positions midway between analysis times on the original images."""
from collections import defaultdict
import sys
from continuity_source import images, window, save
from playback_checks import dest, positions, frame_mask, matrices, stride, pd, cv2, np


def picks():
    k = positions()
    k['next_x'] = k.groupby('piece').x.shift(-1)
    k['next_y'] = k.groupby('piece').y.shift(-1)
    k['speed'] = np.hypot(k.next_x-k.x,k.next_y-k.y)
    k = k[frame_mask(k,'map') & k.speed.notna()].copy()
    # Different subjects over early/middle/late thirds. Include fast vehicles
    # and abrupt changes of speed; choose before viewing any test image.
    k['change'] = k.groupby('piece').speed.diff().abs()
    large = k.class_name.isin(['car','bus','van','truck'])
    two = k.class_name.eq('motorcycle')
    kinds = {'entry':k.link.eq('NW-E')&large, 'rider':k.link.eq('NW-E')&two,
             'west':k.link.eq('NW-W')&large,'other end':k.link.isin(['SE-E','SE-W'])&two,
             'junction':k.movement.notna()&k.link.isna(), 'change':large|two}
    selected = []
    for frames in np.array_split(np.sort(k.source_frame.unique()),3):
        for name,scope in kinds.items():
            pool = k[scope & k.source_frame.isin(frames) & ~k.track_id.isin([a.track_id for a in selected])]
            col = 'change' if name=='change' else 'speed'
            q = pool.loc[pool[col].idxmax()].copy()
            q['kind'] = name
            q['index'] = len(selected)+1
            q['left'] = 40*round(q.x/40)-120
            q['top'] = 40*round(q.y/40)-60
            selected.append(q)
    return pd.DataFrame(selected)


def inspect():
    mats = matrices()
    picks_table = picks()
    todo = defaultdict(list)
    canvas = np.full((18,146,558,3),21,'uint8')
    for i,r in enumerate(picks_table.itertuples()):
        for offset in (0,stride//2):
            todo[r.source_frame+offset].append((i,r,offset))
    for f,image in images(todo):
        for i,r,offset in todo[f]:
            board = canvas[i]
            x0 = 62 if not offset else 318
            board[:120,x0:x0+240] = cv2.warpPerspective(image,window(r.left,r.top)@mats[f],(240,120))
            if not offset:
                cv2.circle(board,(x0+round(r.x-r.left),round(r.y-r.top)),6,(0,228,255),2,16)
                cv2.putText(board,str(i+1),(10,48),0,.6,(245,245,245),1,16)
                cv2.putText(board,str(f+3),(2,84),0,.43,(173,186,193),1,16)
            else:
                for u in range(0,240,10):
                    cv2.line(board,(x0+u,118),(x0+u,127 if u%40==0 else 122),(198,190,175),1)
                    if not u%40:
                        cv2.putText(board,str(u),(x0+max(0,u-9),141),0,.39,(228,228,228),1,16)
                for v in range(0,120,10):
                    cv2.line(board,(x0-7 if v%20==0 else x0-3,v),(x0+1,v),(20,215,233),1)
                    cv2.line(board,(x0+232 if v%20==0 else x0+236,v),(x0+239,v),(20,215,233),1)
    for n in range(3):
        save(dest/f'probes-{n+1}.png',np.vstack(canvas[n*6:n*6+6]))


def compare():
    q = picks()
    m = pd.read_csv(dest/'marks.csv')
    if m.number.tolist()!=q['index'].tolist():
        raise ValueError('Probe order changed')
    q['mark_x'] = m.x.values+q.left
    q['mark_y'] = m.y.values+q.top
    for mode,t in [('hold',0),('move',.5)]:
        q[mode] = np.hypot(q.x+(q.next_x-q.x)*t-q.mark_x,q.y+(q.next_y-q.y)*t-q.mark_y)
    cols = ['index','kind','source_frame','track_id','class_name','x','y','next_x','next_y',
            'mark_x','mark_y','hold','move']
    q[cols].to_csv(dest/'midpoints.csv',index=False,mode='x')
    print(q[['index','kind','track_id','hold','move']].round(1).to_string(index=False))
    print(q[['hold','move']].agg(['count','median','max']))


if __name__=='__main__':
    cv2.setNumThreads(2)
    {'inspect':inspect,'compare':compare}[sys.argv[1]]()
