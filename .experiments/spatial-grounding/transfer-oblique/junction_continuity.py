"""Extend observed inbound pairs across the central gap, never across a lost ID."""
from arms import *
from network_groups import family
from collections import deque
incoming={k:np.array(p,float) for k,p in arms.items() if k.endswith(' in')}
core=cv2.convexHull(np.float32([pt for k,p in arms.items() for pt in (p[2:] if k in incoming else p[:2])]))
def basis(p):
    a,b=p.reshape(2,2,2).mean(1)
    u=b-a
    length=np.linalg.norm(u)
    return b,np.array([u,[-u[1],u[0]]])/length,length,np.linalg.norm(p[2]-p[3])
axes={k:basis(p) for k,p in incoming.items()}
class Continuity:
    def __init__(self):
        self.tracks={}
        self.prev=set()
    def step(self,f,obs):
        self.tracks={i:v for i,v in self.tracks.items() if f-v[1][-1][0]<=12}
        slow={k:[] for k in incoming}
        pairs={k:set() for k in incoming}
        for i,kind,x,y in obs:
            if family(kind) not in ('large','tricycle'):continue
            point=(float(x),float(y))
            if i not in self.tracks:
                key=next((k for k,p in incoming.items() if cv2.pointPolygonTest(np.float32(p),point,False)>=0),None)
                if key is None:continue
                self.tracks[i]=(key,deque(),False)
            k,h,entered=self.tracks[i]
            b,rot,length,width=axes[k]
            s,lateral=rot@(point-b)
            inside=cv2.pointPolygonTest(np.float32(incoming[k]),point,False)>=0
            central=cv2.pointPolygonTest(core,point,False)>=0
            # Perspective and box centres can leave the sampled strip before reaching the core.
            if not inside and not central and (s>width or abs(lateral)>1.5*width):
                del self.tracks[i]
                continue
            if not entered and h and s-h[0][1]>=.05*length and s<=width:
                entered=True
                self.tracks[i]=(k,h,True)
            h.append((f,s,lateral))
            if not entered:continue
            while h and f-h[0][0]>60:h.popleft()
            dt=f-h[0][0]
            if dt<18 or not (central or inside):continue
            ds=s-h[0][1];dl=lateral-h[0][2]
            scale=30/dt/length
            if ds*scale<-.02 or np.hypot(ds,dl)*scale>(.035 if i in self.prev else .030):continue
            if not inside and abs(lateral)>width*1.5:continue
            slow[k].append((s,lateral,i,not inside))
        for k,group in slow.items():
            width=axes[k][-1]
            for s,x,i,a in group:
                for t,y,j,b in group:
                    if (a or b) and .10*width<t-s<=1.35*width and abs(x-y)<.52*width:
                        pairs[k].update([i,j])
        self.prev=set().union(*pairs.values())
        return pairs
if __name__=='__main__':
    tracks=list(map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()))
    assert len(tracks)==1996
    base=pd.read_csv(out/'arrival.csv',keep_default_na=False,dtype={'ids':str}).set_index(['frame','arm'])
    state=Continuity()
    rows=[]
    for f,obs in tracks:
        groups=state.step(f,obs)
        if f<60:continue
        for k,g in groups.items():
            old=set(map(int,base.loc[(f,k),'ids'].split()))
            # A central pause alone is not evidence of an upstream queue.
            if not old:g=set()
            assert g.issubset({v[0] for v in obs})
            rows.append((f,k,len(old),len(g-old),len(old|g),' '.join(map(str,sorted(g-old)))))
    df=pd.DataFrame(rows,columns='frame arm prior extra total ids'.split())
    df.to_csv(out/'continuity.csv',index=False)
    for k,g in df.groupby('arm'):
        z=g[g.extra>0]
        print(k,len(z),z.frame.min(),z.frame.max(),len(z[z.frame<8814]),len(z[z.prior==0]))
    print(df[(df.frame==11964)&(df.arm=='UR in')].to_string(index=False))
