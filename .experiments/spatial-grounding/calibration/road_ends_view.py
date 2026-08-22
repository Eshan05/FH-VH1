"""Endpoint marks: one peak frame per distinct nominal group, before estimating ends."""
from collections import defaultdict
from road_strips import pd, src
from road_draw import (np, pd, cv2, out, View, T, INK, BG, GOLD, DARK, images, text, titles)

PPM = 24
CX = 240
CY = 68


def ends(view, r):
    origin = np.array([r.east, r.north])
    line = view.lanes[r.lane]
    u = line[-1]-line[0]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1],u[0]])
    return origin, u, v


def mat(view, r):
    origin, u, v = ends(view,r)
    m = np.eye(3)
    m[:2,:2] = np.array([u,-v])*PPM
    m[:2,2] = [CX,CY] - m[:2,:2]@origin
    return m @ T @ view.mats[r.source_frame]


def marked_tile(view,r,raw):
    tile = cv2.warpPerspective(raw, mat(view,r), (2*CX,2*CY))
    panel = np.full((180,2*CX+10,3),BG,np.uint8)
    panel[:2*CY,:2*CX] = tile
    labels = []
    for x in range(0,2*CX,10):
        shade = GOLD if x==CX else INK
        cv2.line(panel,(x,2*CY),(x,2*CY+(14 if x%40==0 else 6)),shade,1,16)
        if x%40==0:
            labels.append(text(max(x,6),166,str(x),15,shade,'mm'))
    titles(panel,labels)
    cv2.circle(panel,(CX,CY),5,DARK,2,16)
    cv2.circle(panel,(CX,CY),4,GOLD,1,16)
    return panel


def draw(view, held=False):
    q = pd.read_csv(out/'centred-queues.csv').query("model == 'road'")
    peak = q.loc[q.groupby(['lane','ids']).span_m.idxmax()].sort_values('source_frame')
    targets = defaultdict(list)
    if held:
        keys = ['source_frame','track_id']
        eligible = pd.read_csv(src/'tracks.csv')[keys+['queue_type']]
        marked = {int(j) for v in q.ids for j in v.split()}
        k = view.tracks.merge(eligible,on=keys,validate='1:1')
        unseen = k[k.lane.notna() & k.queue_type & ~k.track_id.isin(marked)]
        for i,(track,g) in enumerate(unseen.groupby('track_id')):
            targets[g.source_frame.iloc[len(g)//2]].append((i,[track]))
    else:
        for i,r in enumerate(peak.itertuples()):
            ids = r.ids.split()
            targets[r.source_frame].append((i,[int(ids[0]),int(ids[-1])]))
    canvas = np.full((sum(map(len,targets.values())),180,620 if held else 1110,3),BG,np.uint8)
    for f, raw in images(targets):
        g = view.by_frame[f]
        for i, pair in targets[f]:
            row = canvas[i]
            titles(row, [text(10,49,str(f),21,INK),text(10,93,' / '.join(map(str,pair)),19,GOLD)])
            for j,track in enumerate(pair):
                r = g[g.track_id.eq(track)].iloc[0]
                left = 130 + j*(2*CX + 10)
                row[:,left:left+2*CX+10] = marked_tile(view,r,raw)
    name = 'ends-hold.jpg' if held else 'ends-review.jpg'
    if not cv2.imwrite(str(out/name), np.vstack(canvas)):
        raise IOError('Endpoint review')


if __name__ == '__main__':
    cv2.setNumThreads(3)
    import sys
    draw(View(), '--hold' in sys.argv)
