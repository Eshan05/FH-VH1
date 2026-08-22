"""Revisit each assigned crossing against unaltered source crops, including the abstentions."""
from collections import defaultdict
from road_draw import (np, pd, cv2, out, View, T, TURNS, INK, BG, GOLD, DARK, images, transform,
                       text, titles, pixels, line, W, H)

def review(view):
    events = pd.read_csv(out/'movements.csv').query("model == 'road'").sort_values(
        ['status','movement','origin','track_id'])
    wanted = defaultdict(list)
    tiles = np.full((len(events),154,1460,3),BG,np.uint8)
    for j, e in enumerate(events.itertuples()):
        g = view.tracks[view.tracks.path_id.eq(e.path_id) &
                        view.tracks.source_frame.between(e.first_frame,e.last_frame)]
        tile = tiles[j]
        status = 'single' if e.min_heading_paths == 1 else e.status
        color = TURNS[e.movement] if status == 'continuous' else GOLD
        titles(tile,[text(12,31,str(e.track_id),22,INK,bold=True),
                     text(12,66,e.movement,20,color),
                     text(12,101,status,17)])
        for which,i in enumerate(np.rint(np.linspace(0,len(g)-1,6)).astype(int)):
            a = g.iloc[i]
            wanted[a.source_frame].append((j, which, [a.east,a.north]))
        for _,part in g.groupby('piece'):
            p = pixels(view.map, part[['east','north']].to_numpy())
            p = np.int32(p*.29+[1210,8])
            line(tile,p,color,2)
            cv2.circle(tile,p[-1],4,color,-1,16)
    planes = []
    samples = view.frames[2::8]
    for stamp, raw in images(set(wanted).union(samples)):
        if stamp in samples:
            hom = view.map @ T @ view.mats[stamp]
            planes.append(cv2.warpPerspective(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY),hom,(W,H)))
        proj = np.linalg.inv(T @ view.mats[stamp])
        for j, which, point in wanted[stamp]:
            x,y = pixels(proj,[point])[0]
            crop = raw[y-110:y+110,x-154:x+154]
            tile = cv2.resize(crop,(176,126),interpolation=cv2.INTER_AREA)
            cv2.circle(tile,(88,63),4,DARK,2,16)
            cv2.circle(tile,(88,63),3,GOLD,1,16)
            offset = 122 + which*180
            tiles[j,4:130,offset:offset+176] = tile
            titles(tiles[j],[text(offset+88,140,str(stamp),14,INK,'mm')])
    pavement = np.percentile(planes,35,axis=0).astype(np.uint8)
    if not cv2.imwrite(str(out/'crossing-base.png'),pavement):
        raise IOError('Map image')
    for i in range(0,len(events),7):
        if not cv2.imwrite(str(out/f'crossings-{i//7+1}.jpg'),np.vstack(tiles[i:i+7])):
            raise IOError('Contact sheet')


if __name__ == '__main__':
    cv2.setNumThreads(3)
    review(View())
