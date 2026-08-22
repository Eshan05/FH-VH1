"""Build a local HTML viewer from the frozen outputs. No tile server, CDN or runtime fetch."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from approach_views import S, en, transform
from network_movie import DEST, MAP, GROUND, CAM, W, FPS, stride, PALETTE, data
from network_partial import context_keys
from network_sections import geometry
from road_metrics import subsection


def records(df):
    return json.loads(df.to_json(orient="records",double_precision=5))


def pack():
    k=pd.read_csv(MAP/"samples.csv.gz",low_memory=False)
    events=pd.read_csv(MAP/"movements.csv")
    times=pd.read_csv(MAP/"bands.csv")
    clock=sorted(int(f) for f in k.source_frame.unique())
    if clock!=list(range(clock[0],clock[-1]+1,stride)):
        raise ValueError("Unexpected time base")
    segments=list(geometry().values())
    def xy(a):
        return transform(GROUND@S,a).round(2).tolist()
    shapes=[dict(id=b.key,link=b.link,basis=b.basis,side=b.side,
                 axis=xy(b.axis),ring=xy(b.ring),length=round(b.length,1)) for b in segments]
    series=[]
    for b in segments:
        q=times[times.band==b.key].sort_values("source_frame")
        if list(q.source_frame)!=clock:
            raise ValueError("Incomplete band clock")
        cols="centres median_kmh speed_n slow queued max_span_m max_visible_m".split()
        series.append(json.loads(q[cols].to_json(orient="values",double_precision=1)))
    groups=[]
    for layer in ["queues","body-comparison"]:
        for r in pd.read_csv(MAP/f"{layer}.csv").itertuples():
            b=geometry()[r.band]
            line=xy(subsection(b.axis,r.tail_m,r.head_m))
            full=xy(subsection(b.axis,r.body_tail_m,r.body_head_m)) if pd.notna(r.visible_m) else None
            groups.append(dict(frame=r.source_frame,band=b.key,ids=list(map(int,r.ids.split())),
                               span=round(r.span_m,2),status=r.body_status,
                               visible=round(r.visible_m,2) if full else None,layer=layer,
                               boundary=bool(r.near_start or r.near_end),line=line,full=full))
    episodes={}
    if (MAP/"queue-episodes.csv").exists():
        for e in pd.read_csv(MAP/"queue-episodes.csv").dropna(subset=["ids"]).itertuples():
            phase={"head departure":"head ID changed","joining":"new member ID"}.get(e.phase,e.phase)
            episodes[e.frame,e.band,e.ids]=f"Episode {e.episode} / {phase} / "
    for lag in range(3):
        path=MAP/f"bounded-{lag}.csv"
        for r in pd.read_csv(path).itertuples():
            b=geometry()[r.band]
            groups.append(dict(frame=r.source_frame,band=b.key,ids=list(map(int,r.ids.split())),
                               span=round(r.span_m,2),status=(episodes.get((r.source_frame,r.band,r.ids),"") if lag==1 else "")+f"Tracker feed / available {r.available_frame}",
                               visible=None,layer=r.layer,boundary=False,
                               line=xy(subsection(b.axis,r.tail_m,r.head_m)),full=None))
    paths=[]
    for p in sorted(data("desire-lines"),key=lambda t:-t["properties"]["crossings"]):
        a=p["properties"]
        paths.append(dict(origin=a["origin"],destination=a["destination"],count=a["crossings"],
                           piece=a["piece"],id=a["track_id"],
                           points=xy(en(p["geometry"]["coordinates"]))))
    palette=["#%02x%02x%02x"%color[::-1] for color in PALETTE]
    k[["u","v"]]=transform(GROUND,k[["x","y"]].values)
    k["assigned"]=k.map_link.notna()
    context=context_keys(MAP)
    keys=pd.MultiIndex.from_frame(k[["source_frame","track_id"]])
    k["partial"] = keys.isin(list(context))
    for i in k.index[k.partial]:
        leg,flow=context[keys[i]]
        k.at[i,"support"]="from "+leg if flow=="in" else "to "+leg
    k["src"]=k.stage.where(k.source.eq("detector"),"").fillna("")
    text_cols=["map_link","support","band","observed_motion","class_name","src"]
    code={}
    for field in text_cols:
        idx,labels=pd.factorize(k[field].fillna(""))
        k[field]=idx
        code[field]=list(labels)
    pts=k[["u","v",*text_cols,"speed_kmh","heading_deg","lon","lat","stable_height"]].copy()
    pts[["u","v","speed_kmh","heading_deg"]]=pts[["u","v","speed_kmh","heading_deg"]].round(2)
    values=json.loads(pts.to_json(orient="values",double_precision=8))
    users=[]
    for piece,g in k.groupby("piece"):
        if g.track_id.nunique()!=1 or not g.source_frame.diff().dropna().eq(stride).all():
            raise ValueError("Cannot interpolate across a hole")
        # A track can have no road match at all. Its empty network interval
        # keeps it out of the default layer without losing it from ID lookup.
        idx=g.index[g.assigned | g.route.notna() | g.partial]
        lo,hi=(int(idx[0]-g.index[0]),int(idx[-1]-g.index[0])) if len(idx) else (0,-1)
        users.append(dict(id=int(g.track_id.iloc[0]),piece=int(piece),first=int(g.source_frame.iloc[0]),
                      lo=lo,hi=hi,p=[values[i] for i in g.index]))
    arms=[dict(name=a["properties"]["label"],axis=xy(en(a["geometry"]["coordinates"])))
          for a in data("network") if a["properties"]["role"]=="side reference"]
    return dict(start=clock[0],end=clock[-1],fps=FPS,stride=stride,width=W,height=CAM,arms=arms,
                journeys=records(events),shapes=shapes,series=series,code=code,users=users,
                paths=paths,groups=groups,palette=palette)


def build(icons,script,dest,refresh):
    template=Path(__file__).with_name("network_view.html").read_text(encoding="utf-8")
    script=script.read_text(encoding="utf-8")
    def icon(m):
        return (icons/"icons"/(m.group(1)+".svg")).read_text(encoding="utf-8")
    template=re.sub(r"@@([a-z][a-z0-9-]*)@@",icon,template)
    license_text=(icons/"LICENSE").read_text(encoding="utf-8")
    template=template.replace("@@LICENSE@@",license_text.replace("--","- -"))
    payload=json.dumps(pack(),separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    html=template.replace("@@JSON@@",payload).replace("@@SCRIPT@@",script)
    # The viewer remains usable from file: without a server and without the rest of the archive.
    film=DEST/"road.mp4"
    if not film.exists() or film.stat().st_size==0:
        raise ValueError("Missing rectified source video")
    html=html.replace("@@MOVIE@@",base64.b64encode(film.read_bytes()).decode("ascii"))
    if "@@" in html:
        raise ValueError("Unresolved template field")
    if refresh and hashlib.sha256(dest.read_bytes()).hexdigest()!=refresh.lower():
        raise ValueError("Viewer changed since the previous build")
    with dest.open("w" if refresh else "x",encoding="utf-8") as file:
        file.write(html)
    print(dest.name,round(dest.stat().st_size/1024**2,2),"MiB")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("icons",type=Path,help="Local lucide-static directory")
    p.add_argument("--script",type=Path,default=DEST/"view"/"network_view.js")
    p.add_argument("--out",type=Path,default=DEST/"index.html")
    p.add_argument("--refresh",help="Expected SHA-256 of a previously generated viewer")
    a=p.parse_args()
    build(a.icons,a.script,a.out,a.refresh)
