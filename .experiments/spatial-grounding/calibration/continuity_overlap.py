"""Audit simultaneous raw footprints. An overlap is not by itself a duplicate."""
from continuity_source import clips,pd,np,out
from continuity_final import trial as measured
from approach_views import PPM,transform

trial = out/'overlap'


def cover(a,b):
    left = np.maximum(a[:2],b[:2])
    right = np.minimum(a[2:],b[2:])
    shared = np.prod(np.maximum(right-left,0))
    return float(shared/min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))


def witnesses(c,t):
    for f,g in t.groupby('source_frame'):
        coords = g[['x','y']].values
        raw = c.boxes(f)
        pts = transform(c.matrix(f),(raw[:,:2]+raw[:,2:4])/2)
        distance = np.linalg.norm(pts[:,None]-coords[None,:],axis=2)
        tags = g.track_id.to_numpy()
        labels = g.class_name.to_numpy()
        bike,bus = labels=='motorcycle',labels=='bus'
        four = ~bike
        sep = np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
        # Deliberately broad. Only the classification step can remove a point.
        sizes = np.where(bike,2, np.where(bus,8,4))*PPM
        plausible = ((bike[:,None]&bike[None,:])|(four[:,None]&four[None,:]))
        i,j = np.where(np.triu(plausible&(sep<=np.maximum(sizes[:,None],sizes[None,:])),1))
        idx = {}
        for k in set(i)|set(j):
            kind = raw[:,5]==3 if bike[k] else np.isin(raw[:,5],[2,4,5,6,7])
            options = np.flatnonzero(kind&(distance[:,k]<=12))
            if len(options):
                idx[k] = options[distance[options,k].argmin()]
        for u,v in zip(i,j):
            a,b = idx.get(u),idx.get(v)
            ratio = size = np.nan
            if a is not None and b is not None:
                ratio = cover(raw[a,:4],raw[b,:4])
                area = np.prod(raw[[a,b],2:4]-raw[[a,b],:2],axis=1)
                size = min(area)/max(area)
            yield dict(clip=c.name,a=tags[u],b=tags[v],ca=labels[u],cb=labels[v],
                     f=f,x0=coords[u,0],y0=coords[u,1],x1=coords[v,0],y1=coords[v,1],
                     i=a,j=b,d=sep[u,v],ios=ratio,area_ratio=size)


def survey(t,w):
    by_key = dict(tuple(t.groupby('track_id')))
    for (a,b),p in w.groupby(['a','b']):
        if len(p)<3 or p.ios.max()<.35:
            continue
        u,v = by_key[a],by_key[b]
        both = u.merge(v,on='source_frame')
        dist = np.hypot(both.x_x-both.x_y,both.y_x-both.y_y)
        xy = both[['x_x','y_x']].values
        start,end = [(i.source_frame.min(),i.source_frame.max()) for i in (u,v)]
        inside = (start[0]<=end[0] and start[1]>=end[1]) or (end[0]<=start[0] and end[1]>=start[1])
        yield dict(clip=p['clip'].iat[0],a=a,b=b,ca=u.class_name.mode().iat[0],
                  cb=v.class_name.mode().iat[0],n=len(both),valid=p.ios.count(),matched=p.ios.ge(.5).sum(),
                  n_a=len(u),n_b=len(v),inside=inside,first=both.source_frame.min(),last=both.source_frame.max(),
                  shortest=dist.min(),median=dist.median(),worst=dist.max(),ios=p.ios.median(),
                  area=p.area_ratio.median(),extent=np.linalg.norm(np.ptp(xy,axis=0)))


if __name__=='__main__':
    trial.mkdir(exist_ok=True)
    pairs = []
    for c in clips():
        t = pd.read_csv(measured/f'input-{c.name}.csv')
        target = trial/f'frames-{c.name}.csv'
        if target.exists():
            p = pd.read_csv(target)
        else:
            p = pd.DataFrame(witnesses(c,t))
            p.to_csv(target,index=False)
        pairs.extend(survey(t,p))
    result = pd.DataFrame(pairs)
    result.to_csv(trial/'pairs.csv',index=False)
    print(result.groupby('clip').size())
    print(result[(result.matched>=2)&(result.valid>=.5*result.n)&(result.ios>.45)].sort_values(
          'matched',ascending=False).head(20).round(2).to_string(index=False))
