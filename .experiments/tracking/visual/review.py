from pathlib import Path
from collections import defaultdict
from itertools import combinations
import csv,json,sys
root=Path(__file__).resolve().parent
def iou(a,b):
    x,y,w,h=a['b']; l,t,r,d=b['b']
    overlap=max(0,min(w,r)-max(x,l))*max(0,min(h,d)-max(y,t))
    return overlap/((w-x)*(h-y)+(r-l)*(d-t)-overlap)
for key in ['trtIntersection120','trtMulti_Road120','reuse/Intersection330-full']:
    frames=defaultdict(dict)
    tracks=defaultdict(list)
    for r in csv.DictReader((root.parents[2]/'artifacts/pybench'/key/'tracks.csv').open()):
        f=int(r['processed_frame']); i=int(r['track_id'])
        p=dict(i=i,f=f,c=r['class_name'],b=[round(float(r[k])) for k in ('x1','y1','x2','y2')],t=r['time_seconds'],s=int(r['source_frame']))
        frames[f][i]=p
        tracks[i].append(p)
    pairs=defaultdict(list)
    for frame in frames.values():
        for a,b in combinations(frame.values(),2):
            if a['c']==b['c'] and iou(a,b)>.5:
                pairs[tuple(sorted([a['i'],b['i']]))].append(a['f'])
    print(key,'pairs',len(pairs))
    for ids,fs in sorted(pairs.items(),key=lambda x:-len(x[1]))[:4]:
        a=frames[fs[0]][ids[0]]
        print(ids,fs[:8],a['c'],a['b'])
    breaks=[]
    for u,v in combinations(tracks.values(),2):
        a,b=sorted((u,v),key=lambda tr:tr[0]['f'])
        gap=b[0]['f']-a[-1]['f']
        if 1<=gap<=6 and min(len(a),len(b))>=3 and iou(a[-1],b[0])>.25:
            breaks.append((iou(a[-1],b[0]),a[-1],b[0]))
    for z,a,b in sorted(breaks,reverse=True,key=lambda v:v[0])[:6]:
        print(round(z,2),a['i'],b['i'],a['c'],b['c'],a['f'],b['f'],a['b'])
    name=key.split('/')[-1]
    (root/(name+'.json')).write_text(json.dumps(frames))
