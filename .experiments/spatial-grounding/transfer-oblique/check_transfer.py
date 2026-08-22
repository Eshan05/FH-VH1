from geometry_local import *
from network_groups import family
for key in ("M","I"):
    if key=="I":
        initial=(out/"I.jsonl").read_bytes()
        assert (out/"extended.jsonl").read_bytes().startswith(initial)
    D=data("M" if key=="M" else "extended")
    print(key,len(D),np.percentile([r[2] for r in D.values()],[50,95,100]),min(r[1] for r in D.values()))
    lanes=stream(key).lanes
    counts=[]
    for f,(h,n,e,p,d) in D.items():
        if f*1.001/30<(158 if key=="M" else 310):continue
        bands={}
        for r,a in zip(p.itertuples(),transform(mapping(key,h),p[["x","y"]].values) if len(p) else []):
            if family(r.class_name)!="large":continue
            for band,poly in lanes:
                if cv2.pointPolygonTest(poly,tuple(a),False)>=0:
                    if key=="M" or band.key.startswith("NW-E/paint"):
                        bands[band.key]=bands.get(band.key,0)+1
                    break
        counts.append(max(bands.values(),default=0))
    print("3 bodies same band",sum(x>=3 for x in counts),len(counts))
    q=pd.read_csv(out/(key+"-compare-groups.csv"),dtype={"ids":str})
    marks=pd.read_csv(out/(key+"-compare-marks.csv"))
    if key=="M":marks=marks[(marks.width==10.5)&(marks.length==40)]
    print(marks.groupby("model")[["visible","detected","tracked","matched","members"]].sum())
    for model,g in q.groupby("model"):
        spans=[]
        for f,part in g.groupby("frame"):
            ids=set(map(int," ".join(part.ids).split()))
            p=D[f][3]
            xy=p[p.track_id.isin(ids)][["x","y"]].values
            spans.append(np.ptp(xy@([.53,-.848] if key=="M" else [-.845,.535])))
        print(model,"predicted spans",np.percentile(spans,[0,50,100]),"latency frames",sorted(set(g.available-g.frame)))
    if key=="I":print(marks.round(1).to_string(index=False))
