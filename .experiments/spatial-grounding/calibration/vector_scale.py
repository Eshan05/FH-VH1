"""Vector-only scale diagnostics. No imagery, satellite marks or vehicle sizes."""
from register import (root, pair, branch, main, side, transform, rigid, fit, centre,
                      signed, least_squares, en, np, pd, axis)
from functools import lru_cache

@lru_cache(None)
def profile(s):
    def matrix(z):
        T=rigid(z)
        T[:2,2]+=(1-s)*T[:2,:2]@centre
        T[:2,:2]*=s
        return T
    def residual(z):
        a=transform(matrix(z),main)
        b=transform(matrix(z),branch)
        return np.r_[np.mean([signed(a,r[2]) for r in pair],axis=0),signed(b,side[2]),z[2]/.1]
    f=least_squares(residual,fit.x,loss='soft_l1',bounds=([-30,-30,-.26],[30,30,.26]))
    assert f.success
    return matrix(f.x),np.sqrt(np.mean(f.fun[:-1]**2))

def cross(line,origin,u,v):
    # Intersect a transverse cut with actual finite map segments.
    x=(line-origin)@u
    idx=np.where((x[:-1]>0)!=(x[1:]>0))[0]
    pts=line[idx]+np.diff(line,axis=0)[idx]*(x[idx]/(x[idx]-x[idx+1]))[:,None]
    if not len(pts):return np.nan
    offsets=(pts-origin)@v
    return offsets[np.argmin(abs(offsets))]

def sections(cars):
    for arm,g in cars.groupby('approach'):
        xy=en(g[['lon','lat']])
        u=axis(xy)
        v=u[::-1]*[-1,1]
        along=xy@u
        across=xy@v
        for x in np.arange(np.ceil(along.min()/5)*5,along.max(),5):
            sub=g.assign(offset=across)[abs(along-x)<2.5]
            med=sub.groupby(['direction','track_id']).offset.median().groupby(level=0)
            if len(med.size())!=2 or med.size().min()<3:continue
            y=med.median().to_numpy()
            yield arm,x,u,v,y,med.size().min()

if __name__=='__main__':
    import sys
    df=pd.read_csv(root.parent/'class-flow/tracks.csv')
    subset=sys.argv[1] if len(sys.argv)>1 else 'all'
    if subset!='all':
        df=df[df.class_name==subset]
    samples=list(sections(df[df.state=='corridor']))
    rows=[]
    for s in np.round(np.arange(.7,1.601,.01),2):
        T,rms=profile(s)
        R=T[:2,:2]/s
        for arm,x,u,v,y,n in samples:
            origin=transform(T,[x*u+y.mean()*v])[0]
            offsets=[cross(line,origin,R@u,R@v) for _,_,line in pair]
            gap=abs(y[1]-y[0])
            mapped=abs(offsets[1]-offsets[0])
            rows.append([arm,x,n,s,rms,gap,mapped,abs(mapped-s*gap)])
    data=pd.DataFrame(rows,columns='arm section min_tracks scale shape_rms traffic_gap map_gap mismatch'.split())
    data=data.groupby(['arm','section']).filter(lambda d:d.mismatch.notna().all())
    data.to_csv(root/('vector_sections.csv' if subset=='all' else f'vector_sections_{subset}.csv'),index=False)
    p=data.groupby('scale').shape_rms.first()
    print(p.loc[[.8,1.,1.2,1.4]],p.idxmin(),p.min())
    print(data[data.scale==1].groupby('arm').agg({'section':'size','traffic_gap':'median','map_gap':'median'}))
    e=data.groupby(['scale','arm']).mismatch.median().unstack()
    if len(e.columns)!=2:
        print('Insufficient arms for validation',e.idxmin())
        sys.exit()
    for a,b in [e.columns,e.columns[::-1]]:
        s=e[a].idxmin()
        print(a,s,'test',b,e.at[1,b],e.at[s,b])
