from collect import *
import time
det=l1.RoadUserDetector(cfg["backend"],cfg["model"],"0",1280,.15,.5,800,False)
tracker=l1.make_tracker("fasttrack",.35,.15,30,"0")
votes=defaultdict(Counter);ids={}
with (out/'junction_full.jsonl').open('x') as fp:
    for f in range(0,11971,6):
        path=out/'junction'/f'{f}.jpg'
        for _ in range(300):
            if (out/'junction'/f'{min(f+6,11970)}.jpg').exists():break
            time.sleep(1)
        img=cv2.imread(str(path))
        assert img.shape==(720,1280,3)
        img=cv2.copyMakeBorder(img,280,280,0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
        d=det.detect(img,"full",1280,.2,"ownership",[])
        tracks=l1.update_tracker(tracker,d,img,l1.EDNET_CANONICAL_NAMES)
        tracks=l1.compact_track_ids(l1.smooth_track_classes(tracks,votes),ids)
        rows=[[int(v.track_id),l1.EDNET_CANONICAL_NAMES[v.class_id],(v.x1+v.x2)/2,(v.y1+v.y2)/2-280] for v in tracks]
        print(json.dumps([f,rows]),file=fp,flush=True)
        if f%1800==0:print(f,len(rows),flush=True)
