"""Contact sheets of the sampled camera images, never drawn from the map backdrop."""
import argparse
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

from approach_views import images,save
from continuity_source import clips,stride
from network_build import DEST,read
from network_links import A

review = DEST/"review"


def selected(q):
    z = q.iloc[np.rint(np.linspace(0,len(q)-1,5)).astype(int)]
    return list(z.itertuples())


def requests(clip):
    path = DEST/str(clip)
    k,info = read(path)
    for r in info[~info.original_crossing].itertuples():
        p=k[k.piece.eq(r.piece)]
        scene=p[p.source_frame.between(r.first-3*stride,r.last+3*stride)]
        yield f"{clip} / {r.track_id}   {r.origin} > {r.destination}",selected(scene)
    ex = pd.read_csv(path/"extensions.csv")
    for (tid,sign,f),g in ex.groupby(["track_id","step","anchor_frame"]):
        q=k[k.track_id.eq(tid)]
        t=q[q.source_frame.between(min(f,g.source_frame.min()),max(f,g.source_frame.max()))]
        yield f"{clip} / {tid}   {'A' if g.arm.iloc[0]==A else 'B'}   {'out' if sign>0 else 'in'}   +{len(g)}",selected(t)


def one_ended(clip):
    path=DEST/str(clip)
    k,_=read(path)
    q=pd.read_csv(path/"map"/"partial.csv")
    for r in q.nlargest(7,"samples").itertuples():
        t=k[k.piece.eq(r.piece)&k.source_frame.between(min(r.first,r.gate),max(r.last,r.gate))]
        yield f"{clip} / {r.track_id}   {r.leg} {r.flow}   {r.samples} observations",selected(t)


def sheets(partial=False):
    review.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    rows=[]
    for c in clips("main" if partial else "all"):
        todo=defaultdict(list)
        for title,sequence in (one_ended if partial else requests)(c.name):
            row = np.full((154,5*146,3),(26,24,21),np.uint8)
            rows.append(row)
            cv2.putText(row,title,(6,18),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),1,cv2.LINE_AA)
            for j,p in enumerate(sequence):
                todo[p.source_frame].append((row,j,p))
        for f,raw in images(sorted(todo)):
            for row,j,p in todo.pop(f):
                off=np.eye(3)
                off[:2,2]=[72-p.x,62-p.y]
                im=cv2.warpPerspective(raw,off@c.matrix(f),(144,124))
                col=(0,220,255) if p.stage=="arm crop" else (92,237,141)
                cv2.circle(im,(72,62),11,col,1,cv2.LINE_AA)
                cv2.putText(im,str(f),(5,118),cv2.FONT_HERSHEY_SIMPLEX,.43,(16,16,16),3,cv2.LINE_AA)
                cv2.putText(im,str(f),(5,118),cv2.FONT_HERSHEY_SIMPLEX,.43,col,1,cv2.LINE_AA)
                row[26:150,j*146:j*146+144]=im
        if todo:
            raise ValueError("Missing review frames")
    for i in range(0,len(rows),7):
        label="partial" if partial else "tails"
        p=review/f"{label}-{i//7+1}.jpg"
        if p.exists():
            raise FileExistsError(p)
        save(p,np.vstack(rows[i:i+7]))
        print(p.name,len(rows[i:i+7]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    sheets(p.parse_args().partial)
