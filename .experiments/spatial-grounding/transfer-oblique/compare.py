from geometry_local import *
from audit import score,product
from causal_motion import CausalLine
from itertools import groupby
import hashlib
assert hashlib.sha256((out/"reference.json").read_bytes()).hexdigest()=="b16033e2c60ad3fda0832a6dfbe0a99f1d52caf5dc7032110c3fc64c2c37f1e4"
def replay(key,w,l,make,D,probe=False):
    s=stream(key,w,l,make)
    rows={}
    calls=[]
    if probe:
        assert s.prepare.__func__ is CausalLine.prepare
        m=sys.monitoring
        m.use_tool_id(3,"check causal")
        m.register_callback(3,m.events.PY_START,lambda code,offset:calls.append(code))
        m.set_local_events(3,CausalLine.prepare.__code__,m.events.PY_START)
    try:
        for f,(h,n,e,p,d) in D.items():
            r=s.push(f,p,S@mapping(key,h,w,l))
            if r:rows[r[0]]=r[1]
        while s.pending:
            f,z=s.emit()
            rows[f]=z
    finally:
        if probe:
            m.set_local_events(3,CausalLine.prepare.__code__,0)
            m.register_callback(3,m.events.PY_START,None)
            m.free_tool_id(3)
            assert calls and all(c is CausalLine.prepare.__code__ for c in calls)
    assert list(rows)==list(D)
    return rows,len(calls)

def run(key):
    multi=key=="M"
    D=data("M" if multi else "extended")
    assert list(D)==list(range(2820,9140,6) if multi else range(8280,11971,6))
    onset,clear=(143,158) if multi else (294,310)
    refs=json.loads((out/"reference.json").read_text())[key]
    metrics=[];marks=[];groups=[]
    for w,l in (product([9,10.5,12],[30,40,50]) if multi else [(0,0)]):
        lanes=stream(key,w,l).lanes
        for name,make in [("Q0",lambda:QueueStream(0)),("Q1",lambda:QueueStream(1)),("CL",CausalLine)]:
            rows,count=replay(key,w,l,make,D)
            if name=="CL":
                checked,count=replay(key,w,l,make,D,True)
                assert rows==checked
            selected={f:[g for g in z if multi or g[2].startswith("NW-E/paint")] for f,z in rows.items()}
            hits=[f for f,z in selected.items() if z]
            runs=[list(g) for _,g in groupby(enumerate(hits),lambda a:a[1]-6*a[0])]
            def coverage(a,b):
                frames=[f for f in D if a<=f*1.001/30<b]
                return [sum(bool(selected[f]) for f in frames),len(frames)]
            metrics.append([w,l,name,count,*coverage(0,onset),*coverage(onset,clear),*coverage(clear,500),len(runs),max(map(len,runs),default=0),hits[0] if hits else None,hits[-1] if hits else None])
            for f in hits:
                groups.extend([[w,l,name,*g] for g in selected[f]])
            for t in map(int,refs):
                f=t*30
                h,n,e,p,d=D[f]
                a=refpoints(key,t)
                if len(a):
                    xy=transform(mapping(key,h,w,l),a)
                    a=a[[ (multi or point[0]>=2560) and any((multi or b.key.startswith("NW-E/paint")) and cv2.pointPolygonTest(poly,tuple(v),False)>=0 for b,poly in lanes) for v,point in zip(xy,a)]]
                ids={int(i) for g in selected[f] for i in g[-1].split()}
                q=p[p.track_id.isin(ids)][["x","y"]].values
                def span(v):return np.ptp(v@([.53,-.848] if multi else [-.845,.535])) if len(v)>1 else np.nan
                marks.append([w,l,name,t,len(a),*[score(a,v,7 if multi else 40) for v in (d,p[["x","y"]].values,q)],len(q),span(a),span(q)])
        print(key,w,l,metrics[-1],flush=True)
    for suffix,values,cols in [
        ("summary",metrics,"calls negative nnegative formation nformation sustained nsustained runs longest first last"),
        ("marks",marks,"t visible detected tracked matched members reference_px predicted_px"),
        ("groups",groups,"frame available band tail head ids")]:
        pd.DataFrame(values,columns=("width length model "+cols).split()).to_csv(out/(key+"-compare-"+suffix+".csv"),index=False)
if __name__=="__main__":run(sys.argv[1])
