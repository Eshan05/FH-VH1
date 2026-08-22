"""Source-rate replay and an unmarked camera layer for the local network viewer."""
import argparse
import json
import subprocess

import cv2
import numpy as np
import pandas as pd

from approach_views import S, en, images, transform
from network_build import BASE, DEST, primary, read
from network_export import public
from junction_views import box, dest as junction
from network_links import FPS, stride
from network_partial import context_keys
from network_sections import geometry
from playback import (Trails, SHIFT, SUB, fade, ink, sub)
from playback_checks import matrices
from road_draw import titles, text, movie, pixels
from road_metrics import subsection

W,H,CAM = 1920,1080,650
GROUND = np.array([[.614,0,44],[0,.614,216],[0,0,1.]])
ROOT = DEST/str(primary)
MAP = ROOT/"map"
BG=(25,24,20)
RULE=(64,65,57)
INK=(243,247,246)
MUTE=(179,183,170)
MINT=(179,244,93)
SKY=(251,182,102)
GOLD=(80,207,255)
ROSE=(175,139,255)
PALETTE=(MINT,SKY,ROSE,GOLD,(255,166,201),(93,236,205),(198,197,255),(242,233,227))
SHEET = np.array([[.602,0,-739],[0,.602,128],[0,0,1.]])


def labels(name):
    return public(name).replace("NW-E","NW in").replace("NW-W","NW out").replace(
           "SE-W","SE in").replace("SE-E","SE out")


def data(name):
    return json.loads((MAP/f"{name}.geojson").read_bytes())["features"]


def route_props(a):
    p=a["properties"]
    return p["origin"],p["destination"]


def sheet_line(item):
    coords=item["geometry"]["coordinates"]
    if item["geometry"]["type"]=="Polygon":
        coords=coords[0]
    return pixels(SHEET@S,en(coords))


def arrow(pic,xy,color):
    end=xy[-1]
    dist=np.linalg.norm(xy-end,axis=1)
    if not (dist>=15).any():
        return
    a=xy[np.flatnonzero(dist>=15)[-1]]
    u=(end-a)/np.linalg.norm(end-a)
    v=np.array([-u[1],u[0]])
    pts=np.rint([end+u*3,end-u*15+v*8,end-u*15-v*8]).astype("int32")
    cv2.fillConvexPoly(pic,pts,color,cv2.LINE_AA)


def overview(flows,index):
    """All actual paths under the selected direction's observed representative."""
    img=np.full((H-CAM,1160,3),BG,"uint8")
    backdrop=cv2.imread(str(junction/"surface.png"))
    to_plane=np.eye(3)
    to_plane[:2,2]=box[:2]
    img[:,:710]=cv2.warpPerspective(backdrop,SHEET@to_plane,(710,H-CAM))
    shade=np.clip(np.minimum(np.arange(H-CAM),np.arange(H-CAM)[::-1])/130,.30,1)
    img[:,:710]=img[:,:710]*(.42*shade[:,None,None])+np.array(BG)*.63
    for item in data("network"):
        prop=item["properties"]
        if prop["role"]=="axis":
            cv2.polylines(img[:,:710],[sheet_line(item)],False,(96,102,88),1,16)
    layer=img.copy()
    for c in data("crossings"):
        cv2.polylines(layer,[sheet_line(c)],False,(166,170,163),1,16)
    img=cv2.addWeighted(img,.41,layer,.59,0)
    flow=flows[index]
    tone=PALETTE[index%len(PALETTE)]
    layer=img.copy()
    for p in data("crossings"):
        if route_props(p)==route_props(flow):
            cv2.polylines(layer,[sheet_line(p)],False,tone,2,16)
    img=cv2.addWeighted(img,.64,layer,.36,0)
    for i,p in enumerate(flows):
        if i!=index:
            pts=sheet_line(p)
            shade=tuple(round(a*.56) for a in PALETTE[i%len(PALETTE)])
            cv2.polylines(img,[pts],False,shade,2,16)
    line=sheet_line(flow)
    cv2.polylines(img,[line],False,BG,10,16)
    cv2.polylines(img,[line],False,tone,5,16)
    cv2.circle(img,tuple(line[0]),9,tone,-1,16)
    cv2.circle(img,tuple(line[0]),4,BG,-1,16)
    arrow(img,line,tone)
    cv2.line(img,(713,22),(713,408),RULE,1)
    cv2.line(img,(1159,22),(1159,408),RULE,1)
    total=sum(p["properties"]["crossings"] for p in flows)
    tags=[text(30,34,"Desire lines",28,INK,bold=True),
          text(30,73,f"{total} individual crossings",21,MUTE),
          text(30,390,"Observed path",21,MUTE),
          text(180,390,f"#{flow['properties']['track_id']}",22,tone,bold=True),
          text(743,34,"Full clip",27,INK,bold=True),
          text(1124,35,"Crossings",20,MUTE,"rm"),
          text(33,239,"NW",20,INK,bold=True),text(682,239,"SE",20,INK,"rm",True),
          text(395,81,"A",20,INK,bold=True),text(578,377,"B",20,INK,bold=True)]
    for i,p in enumerate(flows):
        y=86+i*41
        a,b=route_props(p)
        shade=PALETTE[i%len(PALETTE)]
        if i==index:
            cv2.rectangle(img,(730,y-19),(1140,y+19),(49,51,45),-1)
        cv2.line(img,(745,y),(771,y),shade,5 if i==index else 3,16)
        for x,label in [(790,labels(a)),(936,labels(b))]:
            tags.append(text(x,y,label,22,INK if i==index else MUTE,bold=i==index))
        cv2.arrowedLine(img,(887,y),(916,y),MUTE,2,16,tipLength=.25)
        tags.append(text(1125,y,str(p["properties"]["crossings"]),23,shade,"rm",True))
    titles(img,tags)
    return img


class ActiveGroups:
    def __init__(self,q):
        self.at={f:list(g.itertuples()) for f,g in q.groupby("source_frame")}
        self.arcs={}

    def paint(self,layer,f,dt,matrix):
        for g in self.at.get(f,()):
            key=f,g.band,g.ids
            checked=pd.notna(g.visible_m)
            if key not in self.arcs:
                start,end=(g.body_tail_m,g.body_head_m) if checked else (g.tail_m,g.head_m)
                arc=subsection(geometry()[g.band].axis,start,end)
                self.arcs[key]=sub(transform(matrix@S,arc))
            pts=self.arcs[key]
            for thickness,color in [(11,BG),(6,GOLD)]:
                cv2.polylines(layer,[pts],False,ink(color,.94),thickness,16,SHIFT)
            for x,y in pts[[0,-1]]:
                if checked:
                    cv2.line(layer,(x,y-11*SUB),(x,y+11*SUB),ink(GOLD,1.),4,16,SHIFT)
                else:
                    cv2.circle(layer,(x,y),7*SUB,ink(GOLD,.95),2,16,SHIFT)


def highlighted(k,journeys):
    k=k.copy()
    k["surveyed"]=k.map_link.ne("")
    k["movement"]=k.route.replace("",np.nan)
    ctx=context_keys(MAP)
    keys=pd.MultiIndex.from_frame(k[["source_frame","track_id"]])
    pending=keys.isin(list(ctx))
    if pending.sum()!=len(ctx) or k.loc[pending,"surveyed"].any():
        raise ValueError("Partial observations must be distinct from road matches")
    # Expand the displayed interval, then restore actual assignment flags.
    k.loc[pending,"movement"]="context"
    k["outcome"]=np.where(k.piece.isin(journeys.piece),1.,np.nan)
    a=pd.read_csv(BASE.parent/"playback"/"anchor-arc.csv")
    old=k[["track_id","piece","control_piece","x","y","source_frame"]].rename(
        columns={"track_id":"tag","source_frame":"frame","control_piece":"original","piece":"new"})
    z=a.merge(old,on=["tag","frame"],validate="1:1",suffixes=("","_control"))
    if (len(z)!=len(a) or not z.piece.eq(z.original).all() or
            not np.allclose(z[["x","y"]],z[["x_control","y_control"]],atol=1.e-5)):
        raise ValueError("Stale visual anchor")
    # No display hand-off between IDs. White centres indicate roof anchors.
    z["piece"]=z.new
    z["handoff"]=False
    trails=Trails(k,"map",GROUND,z)
    # A known crossing can contain a conflicting observation at its gate.
    # Keep the continuous trace, but count only the link matches at this instant.
    assigned=set(keys[k.surveyed])
    for f,points in trails.rows.items():
        trails.rows[f]=[(tag,piece,p,nxt,tone,(f,tag) in assigned,birth)
                        for tag,piece,p,nxt,tone,_,birth in points]
        trails.counts[f]=sum(int(r[5]) for r in trails.rows[f])
    if sum(trails.counts.values())!=len(assigned):
        raise ValueError("An assigned sample is missing from the replay")
    trails.size=6
    trails.width=3
    return trails


class Board:
    def __init__(self):
        k,_=read(ROOT)
        j=pd.read_csv(MAP/"movements.csv")
        self.trails=highlighted(k,j)
        self.frames=sorted(k.source_frame.unique())
        self.groups=ActiveGroups(pd.read_csv(MAP/"queues.csv"))
        self.times=pd.read_csv(MAP/"bands.csv").set_index(["source_frame","band"])
        self.plates={}
        self.flows=sorted(data("desire-lines"),key=lambda i:-i["properties"]["crossings"])
        self.sheets=[overview(self.flows,i) for i in range(len(self.flows))]
        self.markers=np.full((CAM,W,3),BG,np.uint8)
        titles(self.markers,[text(32,46,"Radha Chowk",39,INK,bold=True),
              text(34,93,"Baner Road, Pune",23,MUTE),
              text(33,490,"Crossing tracks",21,INK),text(33,530,"Other tracks",21,INK),
              text(33,570,"Context only",21,INK),text(33,610,"Mixed queue",21,INK)])
        from playback import BLUE, MINT as TURQUOISE
        for color,y in [(TURQUOISE,490),(BLUE,530)]:
            cv2.circle(self.markers,(212,y),7,color,-1,16)
        cv2.circle(self.markers,(212,570),7,BLUE,2,16)
        cv2.line(self.markers,(194,610),(230,610),GOLD,5,16)
        self.trim=np.any(self.markers!=BG,axis=2).astype("uint8")*255

    def stats(self,f):
        if f in self.plates:
            return self.plates[f]
        board=np.full((H-CAM,W-1160,3),BG,"uint8")
        tags=[text(29,34,"Road sections",27,INK,bold=True),
              text(724,34,"Vehicles  /  median km/h",20,MUTE,"rm"),
              text(31,86,"Approach",20,MUTE),text(246,86,"Evidence",20,MUTE),
              text(500,86,"Median side",20,MUTE,"rm"),text(724,86,"Outer side",20,MUTE,"rm")]
        rowkeys=[]
        for b in geometry().values():
            pair=(b.link,b.basis,b.part)
            if pair not in rowkeys:
                rowkeys.append(pair)
        proof={"paint":"Paint","paint end":"End paint","streams":"Streams","geometry":"Road sides"}
        for index,(link,basis,part) in enumerate(rowkeys):
            y=132+index*43
            tags.extend([text(31,y,labels(link),22,INK,bold=True),text(246,y,proof[basis],21,MUTE)])
            for key,b in geometry().items():
                if (b.link,b.basis,b.part)!=(link,basis,part):
                    continue
                z=self.times.loc[f,key]
                x=500 if b.side=="median" else 724
                speed=f"{z.median_kmh:.1f}" if pd.notna(z.median_kmh) else "-"
                tags.extend([text(x-79,y,str(int(z.centres)),23,MINT,"rm",True),
                             text(x-64,y,"/",21,MUTE),text(x,y,speed,22,INK,"rm")])
        cv2.line(board,(31,334),(725,334),RULE,1)
        now=self.groups.at.get(f,())
        tags.append(text(31,373,"Longest slow group",22,INK,bold=True))
        best=max(now,key=lambda g:g.visible_m if pd.notna(g.visible_m) else g.span_m,default=None)
        if best:
            direct=pd.notna(best.visible_m)
            slogan=(f"{best.vehicles} users     {best.visible_m:.1f} m visible" if direct
                    else f"{best.vehicles} users     {best.span_m:.1f} m centres")
            if best.motion_dispute:
                slogan="Speed conflict"
        else:
            slogan="None confirmed"
        tags.append(text(725,373,slogan,23,GOLD if best else MUTE,"rm",True))
        titles(board,tags)
        self.plates={f:board}
        return board

    def paint(self,camera,f,dt):
        board=np.empty((H,W,3),np.uint8)
        frame=board[:CAM]
        frame[:]=camera
        self.trails.draw(frame,f,dt,(self.groups,GROUND))
        cv2.copyTo(self.markers,self.trim,frame)
        right=frame[:146,W-380:]
        times=round((f+dt)/FPS,1)
        titles(right,[text(346,46,f"{int(times//60):02d}:{times%60:04.1f}",34,INK,"rm",True),
                      text(346,91,f"{self.trails.counts[f]} on network",22,MUTE,"rm")])
        index=(f+dt-self.frames[0])/len(range(self.frames[0],self.frames[-1]+1))*len(self.sheets)
        i=int(index)
        amount=fade((index-i-.955)/.045) if i<len(self.sheets)-1 else 0.
        board[CAM:,:1160]=self.sheets[i] if not amount else cv2.addWeighted(
            self.sheets[i],1.-amount,self.sheets[i+1],amount,0.)
        board[CAM:,1160:]=self.stats(f)
        cv2.line(board,(0,CAM),(W,CAM),RULE,1)
        fraction=(f+dt-self.frames[0])/(self.frames[-1]-self.frames[0])
        cv2.line(board,(0,H-2),(round(W*fraction),H-2),MINT,3,16)
        return board


def clean_movie(path):
    return subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s",
        f"{W}x{CAM}","-r","30000/1001","-i","-","-vf","scale=1536:520:flags=area",
        "-c:v","libx264","-g","30","-threads","2","-crf","24","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(path)],stdin=subprocess.PIPE)


def render(preview=False,revision=None):
    cv2.setNumThreads(2)
    mats=matrices()
    board=Board()
    first,last=board.frames[0],board.frames[-1]
    frames=[first,first+400,first+1036,last-12] if preview else range(first,last+1)
    jobs=[]
    if not preview:
        clean,film=DEST/"road.mp4",DEST/(revision or "network.mp4")
        if film.exists() or (clean.exists() and not revision):
            raise FileExistsError("Replay exists")
        jobs=[movie(film,W,H,1)]
        if not revision:
            jobs.append(clean_movie(clean))
    try:
        count=0
        for f,raw in images(frames):
            camera=cv2.warpPerspective(raw,GROUND@mats[f],(W,CAM),borderValue=BG)
            dt=(f-first)%stride
            pic=board.paint(camera,f-dt,dt)
            if preview:
                if not cv2.imwrite(str(DEST/"review"/f"context-{f}.jpg"),pic):
                    raise OSError(f"Cannot write preview {f}")
            else:
                jobs[0].stdin.write(pic.tobytes())
                if not revision:
                    jobs[1].stdin.write(camera.tobytes())
                if count%500==0:
                    print(count,"of",len(frames),flush=True)
            count+=1
        if count!=len(frames):
            raise ValueError("Incomplete source video")
    finally:
        for p in jobs:
            p.stdin.close()
        exits=[p.wait() for p in jobs]
        if any(exits):
            raise RuntimeError(f"Encoder status {exits}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--revision",action="store_true",help="Reuse the previously saved clean camera")
    opts=parser.parse_args()
    render(opts.preview,"network-reviewed.mp4" if opts.revision else None)
