from itertools import product
import numpy as np
import pandas as pd

def link(raw):
    # A candidate must move consistently through three real observations.
    # No filling gaps, no sharing detections, no labels in the matching step.
    edges={}
    incoming={}
    for f in sorted(raw):
        if f-6 not in raw or f+6 not in raw:continue
        opts=[]
        # Prune impossible steps before enumerating triples on a full 4K frame.
        def nearby(t,j):
            if not len(raw[t]):return []
            return np.flatnonzero(np.linalg.norm(raw[t][:,:2]-raw[f][j,:2],axis=1)<=85.001)
        triples=((i,j,k) for j in range(len(raw[f])) for i,k in product(nearby(f-6,j),nearby(f+6,j)))
        for i,j,k in triples:
            a,b,c=raw[f-6][i],raw[f][j],raw[f+6][k]
            v,w=(b-a)[:2],(c-b)[:2]
            err=np.linalg.norm(v-w)
            if err>12 or max(np.linalg.norm(v),np.linalg.norm(w))>85 or max(a[2],b[2],c[2])<.35:continue
            opts.append((err,(f-6,i),(f,j),(f+6,k)))
        for _,a,b,c in sorted(opts):
            if edges.get(a,b)!=b or incoming.get(b,a)!=a or edges.get(b,c)!=c or incoming.get(c,b)!=b:continue
            edges[a]=b
            incoming[b]=a
            edges[b]=c
            incoming[c]=b
    rows=[]
    for tid,start in enumerate(sorted(edges.keys()-incoming.keys()),1):
        p=start
        while p:
            f,i=p
            x,y,q=raw[f][i]
            rows.append((f,tid,x,y,q))
            p=edges.get(p)
    tracks=pd.DataFrame(rows,columns=['frame','id','x','y','confidence'])
    return tracks
