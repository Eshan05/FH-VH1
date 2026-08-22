from queue_trial import dest,points,queues,negatives,np,pd,cv2,repo,subprocess
from network_bounded import inputs,replay,table,FPS,stride,QueueStream
from continuity_source import clips,Clip
from junction_transfer import alignment
from collect import root,clips as windows
from network_export import DEST,primary,put,feature,subsection
from time import perf_counter

folder=DEST/str(primary)/"map"
feed=inputs(next(clips("main")))
extra=root/"run"
mats=alignment(extra)
controls=[inputs(Clip(i,extra,seq,mats)) for i,seq in windows.items()]
sections={b.key:b for b,_ in QueueStream(0).lanes}
stats=[]
for policy in ["original","offset","staggered"]:
 for lag in ([1] if policy!="staggered" else range(3)):
    start=perf_counter()
    result,t=replay(feed,lag,policy)
    elapsed=perf_counter()-start
    n=int(lag*FPS//stride)
    q=table(result)
    control={}
    for sample in controls:
        control.update(replay(sample,lag,policy)[0])
    print(policy,lag,[(r.band,r.ids) for r in q[q.source_frame==11960].itertuples()],flush=True)
    stats.append([policy,lag,n*stride/FPS,len(q),sum(bool(control[f]) for f in negatives),np.median(t),np.percentile(t,95),len(feed)/elapsed])
    if policy!="staggered":continue
    for stop in (95,240,330):
        prefix=feed[:stop]
        blank=[(f,d.iloc[:0],m) for f,d,m in feed[stop:]]
        for sample in [prefix,prefix+blank]:
            z,_=replay(sample,lag)
            assert all(z[f]==result[f] for f,_,_ in prefix[:stop-n])
    assert (q.available_frame-q.source_frame).between(0,n*stride).all()
    q["basis"]=q.band.map(lambda b:sections[b].basis)
    q["span_m"]=q.head_m-q.tail_m
    q["layer"]=f"bounded-{lag}"
    q["boundary_eof"]=q.source_frame+int(2*FPS//stride)*stride>feed[-1][0]
    q.to_csv(folder/f"bounded-{lag}.csv",index=False,mode="x")
    put(folder/f"bounded-{lag}.geojson",primary,
        (feature("centre span","LineString",subsection(sections[r.band].axis,r.tail_m,r.head_m),
                 **r._asdict()) for r in q.itertuples(index=False)))
report=pd.DataFrame(stats,columns="policy lag max_seconds snapshots false_positive median_ms p95_ms samples_per_second".split())
report.to_csv(dest/"intersection-cost.csv",index=False)
print(report.round(3).to_string(index=False))
