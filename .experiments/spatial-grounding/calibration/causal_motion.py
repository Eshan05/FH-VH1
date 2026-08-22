"""Forward-only box forecasts and a registered queue hypothesis."""
from collections import deque
import numpy as np
from network_waiting import Waiting
from network_bounded import N, MAX_GAP, MIN_GAP, SLOW_KMH, stride


class Forecast:
    def __init__(self):
        self.history={}
        self.last=None

    def observe(self,f,boxes):
        if self.last is not None and f<=self.last:
            raise ValueError("Expected increasing timestamps")
        self.last=f
        self.history={i:h for i,h in self.history.items() if f-h[-1][0]<=2*stride}
        for i,box in boxes.items():
            self.history.setdefault(i,deque(maxlen=4)).append((f,box.copy()))

    def predict(self,f):
        if self.last is None or f<self.last:
            raise ValueError("Forecasts must follow observations")
        for i,h in self.history.items():
            last,box=h[-1]
            age=f-last
            if age>2*stride or (age>stride and len(h)<3):
                continue
            v=np.zeros(2)
            if len(h)>1:
                dt=last-h[0][0]
                v=((box-h[0][1]).reshape(2,2).mean(axis=0))/dt
            yield i,box+np.tile(v*age,2),age


class CausalLine(Waiting):
    """Confirm a persistent moving platoon, not just vehicles below a speed cutoff."""
    def __init__(self):
        super().__init__(0,identity_only=True)
        self.pairs={}

    def prepare(self,f,order):
        self.pairs={k:v for k,v in self.pairs.items() if f-v[0]<=stride}
        cars=[p for p in order if p.body]
        links=[]
        for a,b in zip(cars,cars[1:]):
            gap=b.station_m-a.station_m
            key=(a.band,a.track_id,b.track_id)
            previous,count,oldgap=self.pairs.get(key,(-1,0,gap))
            speeds=[getattr(p,"travel",np.inf) for p in (a,b)]
            valid=(MIN_GAP<=gap<=MAX_GAP and min(speeds)>=-1 and
                   max(speeds)<=2*SLOW_KMH and abs(speeds[0]-speeds[1])<=SLOW_KMH)
            count=(count+1 if previous==f-stride and gap<=oldgap+.5 else 1) if valid else 0
            self.pairs[key]=(f,count,gap)
            links.append(count>N)
        for j in range(len(links)-1):
            if links[j] and links[j+1]:
                chain=cars[j:j+3]
                if sum(p.track.hi-p.track.lo>p.width for p in chain)>=2:
                    for p in chain:
                        p.slow=True
        return super().prepare(f,order)
