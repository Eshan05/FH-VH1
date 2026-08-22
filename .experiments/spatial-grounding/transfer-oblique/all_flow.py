from arms import *
from collections import defaultdict,Counter
def directions(tracks):
    history=defaultdict(dict)
    for f,rows in tracks:
        if not rows:continue
        xy=np.array([r[2:] for r in rows])
        for k,p in arms.items():
            for r,(x,y) in zip(rows,transform(matrix(p),xy)):
                if 0<=x<64 and 0<=y<320:
                    history[k].setdefault(r[0],[]).append((f,x,y))
    for k in arms:
        runs=[(v[-1][2]-v[0][2],np.mean([a[1] for a in v])) for v in history[k].values()]
        print(k,[(len(q),round(np.mean(q),1) if q else None) for sign in [1,-1] for q in [[x for y,x in runs if sign*y>60]]])
    routes=Counter()
    for k in arms:
        if not k.endswith('in'):continue
        for tid,v in history[k].items():
            if v[-1][2]-v[0][2]<60 or v[-1][2]<240:continue
            for target in arms:
                if target.endswith('out') and tid in history[target]:
                    z=history[target][tid]
                    if z[0][2]<80 and z[-1][2]-z[0][2]>60 and 0<z[0][0]-v[-1][0]<300:
                        routes[k,target]+=1
    print(routes)
if __name__=='__main__':
    directions([json.loads(l) for l in (out/'junction_full.jsonl').read_text().splitlines() if l.endswith(']')])
