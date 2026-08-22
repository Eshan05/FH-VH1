"""Inspect the ends of the incomplete IDs and simultaneous lookalikes. No relinking."""
from itertools import combinations

from east_entries import (BG, GOLD, INK, LIGHT, S, T, cv2, np, pd, dest, run,
                          alignment, stride, text, titles, tracks, transform, window)
from east_video import images, save
from junction_boxes import collapse


def montage(ends, matrices):
    tile_w,tile_h = 360,180
    dt = 2*stride
    height = tile_h+44
    n = (len(ends)+1)//2
    board = np.full((n*height+75,tile_w*4+50,3),BG,'uint8')
    labels = [text(20,36,'Left approach    /    Last observation of each incomplete ID',27,INK,bold=True),
              text(board.shape[1]-22,36,'Same view 0.4 s later on the right',21,LIGHT,'rm')]
    jobs = {}
    for j,row in enumerate(ends.itertuples()):
        y = 75+(j%n)*height
        x = 10+(j//n)*(2*tile_w+30)
        z = window(row.last_x-tile_w/4,row.last_y-tile_h/4,2)
        labels.append(text(x+8,y+tile_h+17,
            f'ID {row.track_id}      /      {row.kind}      /      Frame {row.last}',19,INK))
        for d in [0,1]:
            jobs.setdefault(row.last+d*dt,[]).append((x+d*tile_w,y,z,d))
    for f,raw in images(jobs):
        for x,y,z,d in jobs[f]:
            pane = board[y:y+tile_h,x:x+tile_w]
            pane[:] = cv2.warpPerspective(raw,z@S@T@matrices[f],(tile_w,tile_h),borderValue=BG)
            if not d:
                cv2.circle(pane,(tile_w//2,tile_h//2),34,BG,5,16)
                cv2.circle(pane,(tile_w//2,tile_h//2),34,GOLD,3,16)
    titles(board,labels)
    save(dest/'early.jpg',board)


def coincidences(data, matrices):
    # Review only. Close centres are not a merge rule. Inspect the source box
    # geometries as well as the tracker and show which hypotheses are present.
    found = []
    for f,g in data.groupby('source_frame'):
        for a,b in combinations(g.itertuples(),2):
            delta = np.hypot(a.x-b.x,a.y-b.y)
            if delta>2:
                continue
            raw = np.load(run/f'{f}.npy')
            xy = transform(S@T@matrices[f],(raw[:,:2]+raw[:,2:4])/2)
            near = raw[np.hypot(xy[:,0]-a.x,xy[:,1]-a.y)<10]
            _,exact = collapse(near)
            found.append(dict(source_frame=f,id1=a.track_id,id2=b.track_id,separation_px=delta,
                              proposals=len(near),identical_geometry=len(exact),
                              classes=' '.join(map(str,near[:,5].astype(int)))))
    df = pd.DataFrame(found)
    df.to_csv(dest/'coincident.csv',index=False,float_format='%.6f')
    print(df.to_string(index=False))


if __name__=='__main__':
    cv2.setNumThreads(2)
    entries = pd.read_csv(dest/'entrants.csv')
    k = tracks()
    mats = alignment(run)
    coincidences(k[k.track_id.isin(entries.track_id)],mats)
    montage(entries[entries.outcome.eq('ends early')].sort_values('last_x'),mats)
