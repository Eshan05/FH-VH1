"""Freeze the 330 s road geometry and compare vehicle images from a different time."""
from road_draw import (np, pd, cv2, out, View, T, INK, BG, GOLD, images, text,
                       titles, pixels, transform)
from road_strips import cal, repo, strip_matrix, lanes
from road_metrics import BOUNDARY_FRACTION
from road_ends_view import marked_tile
from road_envelope import box_sizes, image_edges, evaluate
from elevation_video import motion


def earlier():
    view = View()
    ref = next(images([cal['reference_frame']]))[1]
    def reduced(raw):
        return cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY), (1920,1080), interpolation=cv2.INTER_AREA)

    ref = reduced(ref)
    mask = np.full_like(ref,255)
    bands = {}
    widths = {name:np.median(np.linalg.norm(a-b,axis=1)) for name,a,b in lanes()}
    arms = {}
    heading = pd.read_csv(out/'headings.csv').drop_duplicates('link').set_index('link').heading_deg
    for a,xy in view.features:
        if a['role']=='lane':
            bands[a['lane']] = xy.astype('float32')
        if a['role']=='estimated link':
            shape = pixels(np.diag([.5,.5,1.]) @ np.linalg.inv(T), xy)
            cv2.fillPoly(mask,[shape],0)
            # The painted strip is almost empty at 120 s. Test visible ends on
            # other carriageways too, without interpreting them as lane marks.
            key = a['link']
            arms[key] = xy.astype('float32')
            axis = np.split(xy[:-1],2)[0]
            angle = np.radians(heading.loc[key])
            if (axis[-1]-axis[0]) @ [np.sin(angle),np.cos(angle)] < 0:
                axis = axis[::-1]
            view.lanes[key] = axis
    fixed = cv2.goodFeaturesToTrack(ref, maxCorners=2500, qualityLevel=.01, minDistance=9,
                                   mask=cv2.erode(mask,np.ones((41,41),np.uint8)))
    d = pd.read_csv(repo/'artifacts/l3/pulse120/kinematics.csv')
    frames = sorted(d.source_frame.unique())
    chosen = [frames[int(len(frames)*p)] for p in (.12,.5,.88)]
    strip = strip_matrix(16)[0]
    seen, tiles, rows, masks, centre_labels = set(), [], [], [], []
    for f,raw in images(chosen):
        current, n, err = motion(ref, reduced(raw), fixed)
        print('Earlier frame',f,'static fit inliers',n,'median residual px',round(err,3))
        view.mats[f] = np.linalg.inv(current)
        local = T @ view.mats[f]
        plane = cv2.warpPerspective(raw,strip@local,(1510,240))
        cv2.rectangle(plane,(0,216),(1510,239),BG,-1)
        for x in range(50,1510,50):
            cv2.line(plane,(x,208),(x,220),INK,1,16)
        titles(plane,[text(15,28,str(f),21,INK,bold=True)]+[
            text(x,229,str(x),15,INK,'mm') for x in range(100,1500,100)])
        masks.append(plane)
        a = d[d.source_frame.eq(f)&d.class_name.isin(['car','van','bus','truck'])].copy()
        a[['east','north']] = transform(local,a[['center_x','center_y']])
        a['piece'] = a.track_id
        a['lane'] = ''
        for lane,ring in {**arms, **bands}.items():
            inset = widths[lane]*BOUNDARY_FRACTION if lane in widths else 0
            a.loc[[cv2.pointPolygonTest(ring,(r.east,r.north),True)>inset for r in a.itertuples()],'lane'] = lane
        a[['x','y']] = transform(strip,a[['east','north']])
        centre_labels.append(a[['source_frame','track_id','class_name','x','y','lane']].rename(columns={'lane':'zone'}))
        a = a[(a.lane!='') & ~a.track_id.isin(seen)]
        if not len(a):
            continue
        sizes = box_sizes(view,a)
        for r in a.merge(sizes,on=['source_frame','track_id','piece'],how='left',validate='1:1').itertuples():
            seen.add(r.track_id)
            rear,front = image_edges(view,raw,r) if np.isfinite(r.chord) else (np.nan,np.nan)
            rows.append([f,r.track_id,r.chord,r.length,r.median_length,rear,front])
            tile = np.full((180,600,3),BG,np.uint8)
            tile[:,110:] = marked_tile(view,r,raw)
            titles(tile,[text(10,52,str(f),21,INK),text(10,94,str(r.track_id),20,GOLD)])
            tiles.append(tile)
    for j in range(0,len(tiles),14):
        page = tiles[j:j+14]
        if len(page)%2:
            page.append(np.full_like(page[0],BG))
        if not cv2.imwrite(str(out/f'earlier-ends-{j//14}.jpg'),
                           np.vstack([np.hstack(page[i:i+2]) for i in range(0,len(page),2)])):
            raise IOError('Missing earlier endpoint sheet')
    if not cv2.imwrite(str(out/'earlier-lanes.jpg'),np.vstack(masks)):
        raise IOError('Missing earlier strip sheet')
    pd.DataFrame(rows,columns='source_frame track_id chord length median_length rear front'.split()).to_csv(
        out/'earlier-estimates.csv',index=False,float_format='%.6f')
    pd.concat(centre_labels).to_csv(out/'earlier-centres.csv',index=False,float_format='%.3f')
    print('Earlier vehicle IDs:',len(rows))
    evaluate(pd.read_csv(out/'earlier-estimates.csv'),'earlier')


if __name__ == '__main__':
    cv2.setNumThreads(3)
    earlier()
