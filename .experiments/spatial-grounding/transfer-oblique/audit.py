from geometry_local import *
from scipy.optimize import linear_sum_assignment
from itertools import product
def score(ref,p,limit):
    if not len(p) or not len(ref):return 0
    d=np.linalg.norm(ref[:,None]-p[None,:],axis=2)
    i,j=linear_sum_assignment(np.where(d<=limit,d,1e6))
    return int((d[i,j]<=limit).sum())

def run(key):
    D=data(key)
    assert len(D)==(1054 if key=="M" else 270),len(D)
    errors=[v[2] for v in D.values()]
    print(key,"registration",np.percentile(errors,[50,95,100]),min(v[1] for v in D.values()))
    refs=json.loads((out/"reference.json").read_text())[key]
    stats=[]
    for w,l in (product([9,10.5,12],[30,40,50]) if key=="M" else [(0,0)]):
        s=stream(key,w,l)
        rows={}
        stages={}
        def observe(f,order):
            for v in order:
                if key=="M" or v.band.startswith("NW-E/paint"):
                    stages.setdefault(f,{} )[v.track_id]=(True,v.confirmed,v.slow)
            return order
        s.prepare=observe
        for f,(h,n,e,p,d) in D.items():
            r=s.push(f,p,S@mapping(key,h,w,l))
            if r:rows[r[0]]=r[1]
        while s.pending:
            f,z=s.emit()
            rows[f]=z
        q=table(rows)
        if key=="I" or (w,l)==(10.5,40):q.to_csv(out/(key+"-groups.csv"),index=False)
        for t in map(int,refs):
            f=t*30
            h,n,e,p,d=D[f]
            ref=refpoints(key,t)
            mat=mapping(key,h,w,l)
            def region(a):
                return (0<=a[0]<=w and 0<=a[1]<=l) if key=="M" else any(
                    b.key.startswith("NW-E/paint") and cv2.pointPolygonTest(poly,tuple(a),False)>=0 for b,poly in s.lanes)
            valid=np.array([region(a) and (key=="M" or a0[0]>=2560) for a,a0 in zip(transform(mat,ref),ref)],bool) if len(ref) else np.zeros(0,bool)
            candidates=ref[valid]
            groups=[g for g in rows[f] if key=="M" or g[2].startswith("NW-E/paint")]
            members=set(int(v) for g in groups for v in g[-1].split())
            xy=p[p.track_id.isin(members)][["x","y"]].values
            limit=7 if key=="M" else 40
            line=np.array([0.,1.]) if key=="M" else np.array([-.845,.535])
            if key=="M":line=np.array([.53,-.848])
            def span(a):return np.ptp(a@line) if len(a)>1 else np.nan
            counts=[score(candidates,p[p.track_id.isin([i for i,v in stages.get(f,{}).items() if v[k]])][["x","y"]].values,limit) for k in range(3)]
            stats.append([w,l,t,len(ref),len(candidates),score(candidates,d,limit),score(candidates,p[["x","y"]].values,limit),len(groups),len(xy),score(candidates,xy,limit),span(candidates),span(xy),*counts])
        hits=q if key=="M" else q[q.band.str.startswith("NW-E/paint")]
        print(w,l,len(hits),hits.source_frame.min(),hits.source_frame.max(),flush=True)
    df=pd.DataFrame(stats,columns="width length t marked in_view detected tracked groups members matched reference_px predicted_px assigned dwell mobile".split())
    df.to_csv(out/(key+"-audit.csv"),index=False)
    print(df[(df.width==10.5)|(df.width==0)].round(1).to_string(index=False))
if __name__=="__main__":run(sys.argv[1])
