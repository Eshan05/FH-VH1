"""Temporal hypothesis, retaining observed positions only."""
from network_bounded import QueueStream, stride, N, MAX_GAP, MIN_GAP, SLOW_KMH
from types import SimpleNamespace

class Waiting(QueueStream):
    def __init__(self,seconds,*,identity_only=False):
        super().__init__(seconds)
        self.identity_only=identity_only
        self.active={}
        self.seq=0
        self.events=[]
        self.previous={}

    def prepare(self,f,order):
        for i in ([] if self.identity_only else reversed(range(len(order)))):
            p=order[i]
            if not p.body or p.slow:
                continue
            speed=getattr(p,"travel",None)
            if speed is None or not -1<=speed<=2*SLOW_KMH:
                continue
            old=self.previous.get((p.band,p.track_id))
            if old and f-old[0]<=N*stride and f-old[1]<=N*stride:
                p.slow=True
                continue
            if not i+1<len(order):
                continue
            lead=order[i+1]
            gap=lead.station_m-p.station_m
            if not lead.slow or not MIN_GAP<=gap<=MAX_GAP:
                continue
            mobile=p.track.hi-p.track.lo>p.width
            if mobile and old and old[0]==f-stride and speed<=old[2] and gap<=old[3]:
                p.slow=True
            elif not mobile and p.confirmed and i and order[i-1].slow and (
                    MIN_GAP<=p.station_m-order[i-1].station_m<=MAX_GAP):
                p.slow=True
        for i,p in enumerate(order):
            key=p.band,p.track_id
            old=self.previous.get(key)
            gap=order[i+1].station_m-p.station_m if i+1<len(order) else -1
            self.previous[key]=(f,old[1] if old else -100000,getattr(p,"travel",-100),gap)
        return order

    def emit(self):
        f,rows=super().emit()
        self.previous={k:v for k,v in self.previous.items() if f-v[0]<=N*stride}
        seen=set()
        candidates=[]
        for j,(_,_,band,tail,head,ids) in enumerate(rows):
            members=set(map(int,ids.split()))
            for num,e in self.active.items():
                overlap=len(members&e.members)
                if e.band==band and overlap and f-e.f<=N*stride:
                    candidates.append((overlap/len(members|e.members),j,num))
        match={}
        for _,j,num in sorted(candidates,reverse=True):
            if j not in match and num not in seen:
                match[j]=num
                seen.add(num)
        for j,(_,_,band,tail,head,ids) in enumerate(rows):
            members=set(map(int,ids.split()))
            if j not in match:
                self.seq+=1
                match[j]=self.seq
            num=match[j]
            old=self.active.get(num)
            phase="first seen" if not old else "reacquired" if f-old.f>stride else (
                "head departure" if old.front not in members else "joining" if members-old.members else "holding")
            self.events.append((f,num,phase,band,tail,head,ids))
            self.active[num]=SimpleNamespace(f=f,band=band,members=members,front=int(ids.split()[-1]))
            for tid in members:
                key=band,tid
                at,last,speed,gap=self.previous[key]
                if 0<=speed<=SLOW_KMH:
                    self.previous[key]=(at,f,speed,gap)
        for num,e in list(self.active.items()):
            if f-e.f>N*stride:
                self.events.append((f,num,"lost or cleared",e.band,None,None,""))
                del self.active[num]
        return f,rows
