"""Independent motion across a side-road mouth and interval checks on raw images."""
import json

from approach_views import links, register, en
from approach_edges import width_prior
from approach_verify import continue_flow, displacement
from junction_views import (dest, base, out, matrices, np, pd, cv2, plane, S, transform,
                            WINDOWS, FPS, FIND)

# We use the same opening in both directions. No lane, origin or destination
# labels from the replay enter the location of the split.
def mouth():
    arms = list(links())
    joins = [a[np.argmax(a[:,0]) if l.startswith('NW-') else np.argmin(a[:,0])]
             for l,a,_ in arms]
    centre = np.mean(joins,axis=0)
    data = json.loads((out/'network.geojson').read_text())
    ends = []
    for f in data['features']:
        if f['properties']['role']!='side approach':
            continue
        xy = transform(S,en(f['geometry']['coordinates']))
        ends.append(xy[np.argmin(abs(xy[:,1]-centre[1]))])
    if len(ends)!=2 or np.ptp(np.array(ends)[:,1])>width_prior()/3:
        raise ValueError('No paired mouth in this map')
    x,y = np.mean(ends,axis=0)
    if y>=centre[1]:
        raise ValueError('Unexpected strip orientation')
    return x,y,float(width_prior())


def flow_points(a,x,y,rx,ry):
    x,y = int(round(x)),int(round(y))
    if x<rx or y<ry or x+rx>=a.shape[1] or y+ry>=a.shape[0]:
        return np.empty((0,1,2),'float32')
    p = cv2.goodFeaturesToTrack(a[y-ry:y+ry+1,x-rx:x+rx+1], maxCorners=48,
                                qualityLevel=.01,minDistance=2,blockSize=3)
    if p is None:
        return np.empty((0,1,2),'float32')
    return p+np.float32([x-rx,y-ry])


def gray(raw,mat,bounds):
    return cv2.cvtColor(plane(raw,mat,bounds),cv2.COLOR_BGR2GRAY)


def mouth_motion():
    x,y,w = mouth()
    area = tuple(round(v) for v in (x-2.5*w,y-1.4*w,x+2.5*w,y+w))
    occ = pd.read_csv(base/'occupancy.csv')
    occ = occ[occ.x.between(x-1.7*w,x+1.7*w)&occ.y.between(y-.5*w,y+.05*w)]
    m = matrices()
    result = []
    # Existing detections came from rectified strips at f; only the target
    # image at f+3 is new. The original strip did not contain any negative y.
    ref = sorted(occ.source_frame.unique())
    frames = {f:i for i,g in enumerate(WINDOWS) for f in FIND if g[0]-.1<=f/FPS<g[1]}
    pairs = {f+3:f for f in ref}
    for t,img,mat,n,err in register(set(ref)|set(pairs)):
        if t in m:
            a = gray(img,m[t],area)
            prev = t
            continue
        f = pairs[t]
        if f!=prev:
            raise ValueError('Pair not aligned')
        b = gray(img,mat,area)
        for r in occ[occ.source_frame.eq(f)].itertuples():
            rx,ry = (max(5,round(.35*s)) for s in (r.length,r.width))
            p = flow_points(a,r.x-area[0],r.y-area[1],rx,ry)
            q,keep = continue_flow(a,b,p)
            dx,dy,support = displacement(p,q,keep)
            result.append([f,frames[f],n,err,r.kind,r.confidence,r.x,r.y,dx,dy,support])
        if len(result)%30<3:
            print('Motion samples',len(result),f,flush=True)
    names = 'source_frame window inliers residual_px kind confidence x y dx dy support'.split()
    df = pd.DataFrame(result,columns=names)
    if set(df.source_frame)!=set(ref) or len(df)!=len(occ):
        raise ValueError('Incomplete fit')
    df.to_csv(dest/'mouth-motion.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    cv2.setNumThreads(2)
    if (dest/'mouth-motion.csv').exists():
        raise FileExistsError('Motion run already available')
    mouth_motion()
