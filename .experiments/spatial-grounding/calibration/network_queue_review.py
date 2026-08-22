"""Show representative small members and the boundary case against registered video."""
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

from approach_views import S, images, save, transform
from continuity_source import clips
from network_build import DEST, primary
from network_groups import geometry
from road_metrics import along


def cards():
    path=DEST/str(primary)/"map"
    k=pd.read_csv(path/"samples.csv.gz")
    q=pd.read_csv(path/"queues.csv")
    body=pd.read_csv(path/"body-comparison.csv")
    pairs=defaultdict(list)
    for _,g in q[q.small_members.gt(0)].groupby("ids"):
        a=g[g.visible_m.notna()]
        if not len(a):
            a=g
        r=a.iloc[len(a)//2]
        pairs[r.source_frame].append((r,"mixed"))
    for r in [q.loc[q.span_m.idxmax()],body.loc[body.visible_m.idxmax()]]:
        pairs[r.source_frame].append((r,"large control" if "test" not in r else "mixed"))
    c=next(clips("main"))
    result=[]
    for f,raw in images(sorted(pairs)):
        for p,title in pairs[f]:
            band=geometry()[p.band]
            ids=[int(t) for t in p.ids.split()]
            z=k[(k.source_frame==f)&k.track_id.isin(ids)]
            x=(z.x.min()+z.x.max())/2
            y=z.y.mean()
            panel=np.full((170,1024,3),(26,24,21),np.uint8)
            hole=np.eye(3)
            hole[:2,2]=[512-x,70-y]
            panel[30:]=cv2.warpPerspective(raw,hole@c.matrix(f),(1024,140))
            desc=f"{f}   {title}   {p.band}    {p.ids}     {p.body_status}"
            cv2.putText(panel,desc,(10,20),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,16)
            for r in z.itertuples():
                pt=round(r.x-x+512),round(r.y-y+100)
                color=(140,252,123) if r.body else (68,219,255)
                cv2.circle(panel,pt,13,color,2,16)
            if np.isfinite(p.visible_m):
                tips=along(band.axis,[p.body_tail_m,p.body_head_m])
                for x1,y1 in np.rint(transform(hole@S,tips)).astype(int):
                    cv2.line(panel,(x1,y1+10),(x1,y1+50),(250,222,88),2,16)
            result.append(panel)
    for i in range(0,len(result),5):
        dest=DEST/"review"/f"groups-{i//5+1}.jpg"
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,np.vstack(result[i:i+5]))


if __name__=="__main__":
    cards()
