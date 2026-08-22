"""Offline diagnostic: known Baner through traffic, not junction turns."""
import csv, subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
repo=root.parents[1]
frames=range(9890,10035,6)
# Visual directions on reference.jpg: upper right = west, lower left = east.
truth={121:'W',18:'W',14:'W',25:'E',80:'E',12:'E',67:'E',72:'E'}
ids={'E':'239844585','W':'250162145','side':'103404832'}
data=pd.read_csv(repo/'artifacts/l3/approach30/kinematics.csv')
data=data[data.source_frame.isin(frames)&data.track_id.isin(truth)&data.kinematics_valid]
lat,lon=data[['local_origin_latitude','local_origin_longitude']].iloc[0]
tree=ET.parse(root/'baner.osm')
nodes={n.get('id'):np.radians([float(n.get('lon'))-lon,float(n.get('lat'))-lat])*6378137*[np.cos(np.radians(lat)),1] for n in tree.findall('node')}
ways={k:np.array([nodes[x.get('ref')] for x in tree.find(f"way[@id='{v}']").findall('nd')]) for k,v in ids.items()}
def closest(pt,line):
    v=np.diff(line,axis=0)
    t=np.clip(((pt-line[:-1])*v).sum(axis=1)/(v*v).sum(axis=1),0,1)
    q=line[:-1]+t[:,None]*v
    dist=np.linalg.norm(q-pt,axis=1)
    i=dist.argmin()
    return dist[i],q[i],v[i]/np.linalg.norm(v[i])
records=[]
for i,g in data.groupby('track_id'):
    g=g.sort_values('source_frame')
    pos=g[['ground_east_m','ground_north_m']].to_numpy()
    for r,p in zip(g.itertuples(),pos):
        local=pos[abs(g.source_frame.to_numpy()-r.source_frame)<=30]
        d=local[-1]-local[0]
        cand={k:closest(p,ways[k]) for k in ['E','W']}
        near=min(cand,key=lambda k:cand[k][0])
        ok=[k for k,(dist,q,v) in cand.items() if dist<=12 and np.linalg.norm(d)>=1 and d@v>=.707107*np.linalg.norm(d)]
        link=ok[0] if len(ok)==1 else '?'
        dist,q,_=cand[link] if link!='?' else (np.nan,[np.nan,np.nan],None)
        records.append(dict(frame=r.source_frame,id=i,expected=truth[i],nearest=near,chosen=link,osm_way=ids.get(link,''),offset_m=dist,e=p[0],n=p[1],snap_e=q[0],snap_n=q[1],x=r.center_x,y=r.center_y))
df=pd.DataFrame(records)
df.to_csv(root/'links.csv',index=False)
for i,g in df.groupby('id'):
    print(i,len(g),truth[i],sum(g.nearest==truth[i]),sum(g.chosen==truth[i]),sum(g.chosen=='?'),round(g.offset_m.median(),2))
print('total',len(df),sum(df.nearest==df.expected),sum(df.chosen==df.expected),sum(df.chosen=='?'))
colors={'E':(212,222,57),'W':(61,175,255),'?':(205,205,205)}
def txt(im,s,x,y,c=(244,244,244),sz=.72):
    cv2.putText(im,s,(x,y),0,sz,(18,18,18),4,16)
    cv2.putText(im,s,(x,y),0,sz,c,2,16)
def pt(e,n):return (round((e+99)*5.6),round((23-n)*5.6))
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,frames.start)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1680x720','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'links.mp4')],stdin=subprocess.PIPE)
try:
    for f in frames:
        if f!=frames.start:
            for _ in range(5):assert cap.grab()
        ok,src=cap.read()
        assert ok
        a=np.full((720,1680,3),23,np.uint8)
        left=a[80:620,:960]
        left[:]=cv2.resize(src,(960,540),interpolation=cv2.INTER_AREA)
        right=a[80:620,968:]
        right[:]=(37,33,30)
        txt(a,f'Intersection   /   {f*1001/30000:.1f} s    /    8 selected vehicles',22,49,sz=.91)
        txt(a,'Baner Road    /    North up',992,49,sz=.91)
        for k,line in ways.items():
            points=np.array([pt(*p) for p in line])
            cv2.polylines(right,[points],False,(78,75,71),24,16)
            cv2.polylines(right,[points],False,colors.get(k,(145,145,145)),2,16)
        txt(right,'Eastbound',16,35,colors['E'])
        txt(right,'Westbound',190,35,colors['W'])
        txt(right,'Unresolved',370,35,colors['?'])
        for r in df[df.frame==f].itertuples():
            color=colors[r.chosen]
            x,y=round(r.x/4),round(r.y/4)
            cv2.circle(left,(x,y),13,color,3,16)
            if r.id in (121,18,80):
                txt(left,str(r.id),x-16,y-20,color)
            p=pt(r.e,r.n)
            if r.chosen!='?':
                q=pt(r.snap_e,r.snap_n)
                cv2.line(right,p,q,(210,210,210),2,16)
                cv2.circle(right,q,5,color,-1,16)
            cv2.circle(right,p,7,(20,20,20),-1,16)
            cv2.circle(right,p,7,color,2,16)
            if r.id in (121,18,80):txt(right,str(r.id),p[0]-15,p[1]-14,color,.6)
        txt(right,'10 m',25,451)
        cv2.line(right,(25,465),(81,465),(240,240,240),3)
        txt(right,'Map data (c) OpenStreetMap contributors  /  ODbL',22,517,sz=.64)
        txt(a,'Offline direction check   /   Not lane assignments',22,678)
        txt(a,'Ring: projection      Dot: matched road centreline',988,678)
        ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
