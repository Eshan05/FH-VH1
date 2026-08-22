"""Secondary motion check on two separated textured windows, without new positions."""
from collections import deque
import sys

from continuity_bodies import (Data, replay, folder, pd, np, cv2, KEY, box_sizes, images,
                              FPS, stride, PPM, W, H, SLOW_KMH, DWELL_S, transform)
from approach_views import S
from junction_patch import match

steps = int(np.ceil(DWELL_S*FPS/stride))


def controls(data):
    k = data.k
    mask = k.queue_type & k.lane.ne('')
    boxes = replay(data,mask)
    old = pd.read_csv(folder/'boxes.csv')
    same = old[KEY].merge(boxes,on=KEY,validate='1:1')
    pd.testing.assert_frame_equal(old,same,rtol=0,atol=1.e-8)
    raw = k[mask].merge(boxes,on=KEY+['observed_id'],validate='1:1')
    sizes = box_sizes(data,raw)
    return raw[KEY+['observed_id','piece','lane','class_name','queue','x','y']].merge(
                   sizes[KEY+['chord']],on=KEY,validate='1:1')


def anchors(now,centre,unit,half,adaptive):
    if not adaptive:
        return np.rint([centre+s*.85*half*unit for s in (-1,1)]).astype(int)
    # Rank texture on this frame, without looking at either match. Use only
    # the inner square for ranking to avoid favouring road/background edges.
    cross = np.array([-unit[1],unit[0]])
    inner = PPM//2
    limit = min(.85*half,half-inner)
    if limit<PPM+1:
        return None
    centers = []
    for side in (-1,1):
        best,point = 0,None
        for forward in np.linspace(max(.4*half,PPM+1),limit,3):
            for offset in (0,-inner,inner):
                x,y = np.rint(centre+side*unit*forward+cross*offset).astype(int)
                tile = now[y-inner:y+inner+1,x-inner:x+inner+1].astype('float32')
                if tile.shape!=(2*inner+1,2*inner+1):
                    continue
                grad = np.clip(np.array(np.gradient(tile)).reshape(2,-1),-40,40)
                score = np.linalg.eigvalsh(grad@grad.T)[0]
                if score>best:
                    best,point = score,(x,y)
        if point is None:
            return None
        centers.append(point)
    a,b = np.array(centers)
    return np.array(centers) if np.abs(a-b).max()>2*PPM else None


def collect(data, checks,adaptive=False):
    by_frame = dict(tuple(checks.groupby('source_frame')))
    history = deque(maxlen=steps)
    units = {}
    for lane,axis in data.lanes.items():
        a,b = transform(S,axis[[0,-1]])
        units[lane] = (b-a)/np.linalg.norm(b-a)
    rows = []
    for f,raw in images(data.clip.frames):
        now = cv2.cvtColor(cv2.warpPerspective(raw,data.clip.matrix(f),(W,H)),cv2.COLOR_BGR2GRAY)
        if len(history)==steps and f in by_frame:
            for r in by_frame[f].itertuples():
                if r.piece not in history[0][1]:
                    continue
                centre = np.array([r.x,r.y])
                points = anchors(now,centre,units[r.lane],r.chord*PPM/2,adaptive)
                # Test the widest baseline first, then the intermediate observations.
                for j,(prior,pos) in enumerate(history):
                    if points is None:
                        shift = np.full((2,2),np.nan)
                        points = shift
                    else:
                        shift = np.array([match(now,prior,x,y,PPM) for x,y in points])
                    error = np.hypot(*(shift[1]-shift[0]))
                    departure = np.linalg.norm(shift-(pos[r.piece]-centre),axis=1).max()
                    valid = bool(error<=2 and departure<=12)
                    rows.append((f,r.track_id,steps-j,*shift.ravel(),error,departure,valid,*points.ravel()))
                    if not valid:
                        break
        history.append((now,{r.piece:np.array([r.x,r.y]) for r in data.by_frame[f].itertuples()}))
    return pd.DataFrame(rows,columns=KEY+['back','rx','ry','fx','fy','error','departure','valid',
                                          'rear_x','rear_y','front_x','front_y'])


def assess(table,name='textures'):
    count = table[table.valid].groupby(KEY).size().rename('passes')
    t = table[table.back.eq(steps)].set_index(KEY).join(count)
    t['passes'] = t.passes.fillna(0).astype(int)
    dt = steps*stride/FPS
    t['rear_kmh'] = (np.hypot(t.rx,t.ry)*3.6/(PPM*dt)).where(t.passes.eq(steps))
    t['front_kmh'] = (np.hypot(t.fx,t.fy)*3.6/(PPM*dt)).where(t.passes.eq(steps))
    t['both_kmh'] = np.maximum(t.front_kmh,t.rear_kmh)
    q = pd.read_csv(folder/'measurements.csv').set_index(KEY)
    result = q.join(t[['passes','rear_kmh','front_kmh','both_kmh']],how='inner',validate='1:1')
    result.to_csv(folder/f'{name}.csv',mode='x')
    both = result.dropna(subset=['both_kmh','flow_kmh'])
    print('Eligible:',len(result),'both:',len(both))
    print(pd.crosstab(both.flow_kmh.le(SLOW_KMH),both.both_kmh.le(SLOW_KMH)))
    print('Threshold differences over 1 km/h:',len(both[both.flow_kmh.le(SLOW_KMH).ne(
          both.both_kmh.le(SLOW_KMH)) & (both.flow_kmh-SLOW_KMH).abs().gt(1)]))
    incomplete = result[result.queue & result.flow_kmh.isna()]
    print(incomplete[['passes','rear_kmh','front_kmh','speed_kmh']].round(2))
    return result


if __name__=='__main__':
    cv2.setNumThreads(2)
    if sys.argv[1]=='controls':
        controls(Data()).to_csv(folder/'controls.csv',index=False,mode='x')
    elif sys.argv[1] in ('collect','adaptive'):
        adaptive = sys.argv[1]=='adaptive'
        target = folder/('selected-offsets.csv' if adaptive else 'offsets.csv')
        if target.exists():
            raise FileExistsError(target)
        evidence = collect(Data(),pd.read_csv(folder/'controls.csv'),adaptive)
        evidence.to_csv(target,index=False,mode='x')
        assess(evidence,'selected' if adaptive else 'textures')
    else:
        raise SystemExit('Choose controls, collect or adaptive')
