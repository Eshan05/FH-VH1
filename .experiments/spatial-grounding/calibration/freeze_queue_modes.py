"""Refit flow evidence before the registration anchor, not over the replay."""
from approach_modes import active,base,faces,sample,modes,trials,EDGE,BAND_GUARD,WINDOWS,FPS,pd
from approach_views import cal

def freeze():
    raw=pd.read_csv(base/"occupancy.csv")
    train=raw[raw.source_frame<cal["reference_frame"]]
    d=active(train)
    for i,(start,end) in enumerate(WINDOWS):
        d.loc[(d.source_frame/FPS).between(start-.1,end),"window"]=i
    pieces=[]
    for key,_,face in faces():
        f=d.assign(link=key,r=sample(d,face),unmasked=sample(d,face,"unmasked_y"),
                   axial=(d.x-face.x.min())/(face.x.max()-face.x.min()))
        pieces.append(f[f.r.between(EDGE,1-EDGE)])
    rows=[]
    for key,f in pd.concat(pieces).groupby("link"):
        pooled=modes(f.r)
        checks=[modes(r,bw) for name,r,bw in trials(f)
                if name in ("all","early","late","west","east","bandwidth-0.085","unmasked")]
        stable=all(t["support"] and abs(t["split"]-pooled["split"])<=BAND_GUARD for t in checks)
        rows.append(dict(link=key,**pooled,supported=stable,last_frame=int(train.source_frame.max())))
    return pd.DataFrame(rows)

if __name__=="__main__":
    from pathlib import Path
    data=freeze()
    print(data)
    data.to_csv(Path(__file__).with_name("queue_modes.csv"),index=False,mode="x")
