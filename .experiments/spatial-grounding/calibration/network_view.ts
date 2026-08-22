// The camera and the geographic layers use the same registered image plane.
// Measurements are stepped. Only the marker between adjacent samples may move.
export {};
type Mode = "live" | "journeys" | "flows" | "queues";
type Pair = [number, number];
type Pt = [number, number, number, number, number, number, number, number,
           number|null, number|null, number, number, boolean];
type User = {piece:number;id:number;first:number;lo:number;hi:number;p:Pt[]};
type Band = {id:string;link:string;basis:string;side:string;axis:Pair[];ring:Pair[];length:number};
type Journey = {track_id:number;piece:number;origin:string;destination:string;first:number;last:number;
  start:number;end:number;samples:number;entry_support:string;exit_support:string;
  in_band:string|null;out_band:string|null;in_age_s:number|null;out_age_s:number|null};
type Group = {frame:number;band:string;ids:number[];span:number;status:string;visible:number|null;
  layer:string;boundary:boolean;line:Pair[];full:Pair[]|null};
type Route = {origin:string;destination:string;count:number;id:number;piece:number;points:Pair[]};
type Stats = [number,number|null,number,number,number,number|null,number|null];
type Facts = {start:number;end:number;fps:number;stride:number;width:number;height:number;
  journeys:Journey[];shapes:Band[];series:Stats[][];users:User[];groups:Group[];paths:Route[];
  arms:{name:string;axis:Pair[]}[];palette:string[];code:Record<string,string[]>};

const byId=<T extends HTMLElement=HTMLElement>(s:string)=>document.getElementById(s) as T;
const facts:Facts=JSON.parse(byId("facts").textContent!);
const {start,end,stride,fps,width,height,users,journeys,shapes,paths,palette,code}=facts;
const camera=byId<HTMLVideoElement>("road"), scene=byId<HTMLCanvasElement>("scene");
const ctx=scene.getContext("2d")!, seek=byId<HTMLInputElement>("seek");
const choice=byId<HTMLSelectElement>("car"), routeChoice=byId<HTMLSelectElement>("route");
const trackInput=byId<HTMLInputElement>("track"), part=byId<HTMLSelectElement>("part");
const tracks=new Map(users.map(u=>[u.piece,u]));
const trips=new Map(journeys.map(j=>[j.piece,j]));
const layers=new Map(shapes.map(b=>[b.id,b]));
const modeList:Mode[]=["live","journeys","flows","queues"];
const names:Record<string,string>={"NW-E":"NW in","NW-W":"NW out","SE-E":"SE out","SE-W":"SE in",south:"Side A",north:"Side B"};
const proof:Record<string,string>={paint:"Paint","paint end":"End paint",geometry:"Road side",streams:"Stream"};
const motionLabels:Record<string,string>={E:"Eastbound",W:"Westbound",in:"Inbound",out:"Outbound"};
const evidence:Record<string,string>={road:"Observed road",prior:"Moving, map prior",gate:"Gate only"};
const sourceName=(s:string)=>s.startsWith("from ")?("From "+place(s.slice(5))):
  s.startsWith("to ")?("To "+place(s.slice(3))):s;
const method:Record<string,string>={centre:"Centre motion verified",distributed:"Body motion verified",
  direct:"Direct image check","centres only":"Ends unconfirmed","motion missing":"Motion unconfirmed",
  "speed conflict":"Conflicting speeds","unconfirmed end":"End unconfirmed","beyond survey":"Beyond survey"};
const colors={live:"#7cf6bd",other:"#7dc2ff",centres:"#ffc451",full:"#ffe597",picked:"#ffffff",muted:"#98aaa7"};
const ukey=(a:Journey|Route)=>a.origin+" > "+a.destination;
const place=(s:string)=>s.split(" > ").map(n=>names[n]||n).join(" → ");
const fmt=(n:number|null,unit="")=>n==null?"–":n.toFixed(1)+unit;
const bandName=(id:string)=>{
  const b=layers.get(id);
  return b?place(b.link)+" · "+proof[b.basis]+" · "+b.side:"Unassigned";
};
const pair=(a:string,b:string)=>'<div class="pair"><span>'+a+'</span><strong>'+b+'</strong></div>';
const stat=(a:string,b:string|number)=>'<div><small>'+a+'</small><span>'+b+'</span></div>';
const pressed=(el:HTMLElement,on:boolean)=>el.setAttribute("aria-pressed",String(on));
const clock=(frame:number)=>{
  const tenths=Math.round(frame*10/fps);
  return String(Math.floor(tenths/600)).padStart(2,"0")+":"+((tenths%600)/10).toFixed(1).padStart(4,"0");
};
const lastFrame=(u:User)=>u.first+(u.p.length-1)*stride;
const at=(u:User,frame:number)=>Math.floor((frame-u.first)/stride);
const asPoint=(p:Pt):Pair=>[p[0],p[1]];
const mediaFrames=end-start;
let mode:Mode="live", selected=journeys[0].piece, inspect:number|null=null;
let all=false, stopAt:number|null=null;
let onMap=false, mixed=true, flow=-1, tick=start, showList=journeys;
let w=0,h=0,dpr=1, zoom=1, dx=0, dy=0, metricFrame=-1, ready=false;
let hoverPoints:Array<{x:number;y:number;piece:number}>=[];
const queueMode=byId("queueMode") as HTMLSelectElement;
const bounded=()=>mode==="queues"&&queueMode.value.startsWith("bounded-");
const layer=()=>mode!=="queues"?"queues":bounded()?queueMode.value:mixed?"queues":"body-comparison";
const currentGroups=(frame:number)=>facts.groups.filter(g=>g.frame===frame&&g.layer===layer());
const active=new Map<number,User[]>();
const byTrack=new Map<number,User[]>();
for(const u of users){
  if(!byTrack.has(u.id))byTrack.set(u.id,[]);
  byTrack.get(u.id)!.push(u);
  for(let i=0;i<u.p.length;i++){
    const f=u.first+i*stride;
    if(!active.has(f))active.set(f,[]);
    active.get(f)!.push(u);
  }
}
for(const parts of byTrack.values())parts.sort((a,b)=>a.first-b.first);
byId("ids").replaceChildren(...[...byTrack.keys()].sort((a,b)=>a-b).map(id=>new Option("",String(id))));
const rawLayer=()=>mode==="live"&&all;

function factor(){return Math.min(w/width,h/height)*zoom}
function screen(p:Pair):Pair{
  const s=factor();
  return [w/2+dx+(p[0]-width/2)*s,h/2+dy+(p[1]-height/2)*s];
}
function constrain(){
  const s=factor();
  const x=Math.max(0,(width*s-w)/2), y=Math.max(0,(height*s-h)/2);
  dx=Math.min(x,Math.max(-x,dx));dy=Math.min(y,Math.max(-y,dy));
}
function center(x:number,y:number,level:number){
  zoom=Math.max(1,Math.min(8,level));
  dx=(width/2-x)*factor();dy=(height/2-y)*factor();constrain();
}
function fit(){
  if(mode==="flows"){
    const xy=paths.flatMap(a=>a.points);
    const x=xy.map(a=>a[0]),y=xy.map(a=>a[1]);
    center((Math.min(...x)+Math.max(...x))/2,(Math.min(...y)+Math.max(...y))/2,
      .72*Math.min(width/(Math.max(...x)-Math.min(...x)),h/Math.min(w/width,h/height)/(Math.max(...y)-Math.min(...y))));
  }else if(mode==="journeys"||inspect!=null){
    const pts=tracks.get(inspect??selected)!.p;
    const x=pts.map(p=>p[0]),y=pts.map(p=>p[1]);
    const s=Math.min(w/width,h/height);
    center((Math.min(...x)+Math.max(...x))/2,(Math.min(...y)+Math.max(...y))/2,
      Math.min(3.5,.83*w/(s*Math.max(1,Math.max(...x)-Math.min(...x))),.72*h/(s*Math.max(1,Math.max(...y)-Math.min(...y)))));
  }else if(mode==="queues"){
    const xs=shapes.filter(b=>b.basis==="paint").flatMap(b=>b.axis.map(p=>p[0]));
    center((Math.min(...xs)+Math.max(...xs))/2,height/2,Math.min(2.25,width/(Math.max(...xs)-Math.min(...xs))*.85));
  }else center(width/2,height/2,1);
}
function segment(pts:Pair[],color:string,lineWidth:number,alpha=1,fill=false){
  if(pts.length<2)return;
  ctx.globalAlpha=alpha;ctx.lineWidth=lineWidth;ctx.strokeStyle=ctx.fillStyle=color;ctx.beginPath();
  ctx.moveTo(...screen(pts[0]));
  for(let i=1;i<pts.length;i++)ctx.lineTo(...screen(pts[i]));
  if(fill)ctx.fill();else ctx.stroke();
  ctx.globalAlpha=1;
}
function point(p:Pair,color:string,r:number,alpha=1,hollow=false){
  const [x,y]=screen(p);
  ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=hollow?"#111714":color;
  ctx.globalAlpha=alpha;ctx.fill();ctx.strokeStyle=hollow?color:"#111714";ctx.lineWidth=1.7;ctx.stroke();ctx.globalAlpha=1;
}
function label(p:Pair,value:string,color:string){
  let [x,y]=screen(p);ctx.font='600 12px "Segoe UI", sans-serif';
  if(x<0||y<0||x>w||y>h)return;
  const length=ctx.measureText(value).width;
  x=Math.max(7,Math.min(w-length-8,x+10));y=y<33?y+26:y-14;
  if(y<13||y>h-6)return;
  ctx.fillStyle="rgba(13,20,20,.93)";ctx.fillRect(x-5,y-14,length+10,20);
  ctx.fillStyle=color;ctx.fillText(value,x,y);
}
function tip(pts:Pair[],color:string){
  const end=screen(pts[pts.length-1]);
  for(let j=pts.length-2;j>=0;j--){
    const a=screen(pts[j]), x=end[0]-a[0],y=end[1]-a[1],d=Math.hypot(x,y);
    if(d<10)continue;
    ctx.save();ctx.translate(...end);ctx.rotate(Math.atan2(y,x));
    ctx.beginPath();ctx.moveTo(5,0);ctx.lineTo(-8,6);ctx.lineTo(-8,-6);
    ctx.fillStyle=color;ctx.fill();ctx.restore();break;
  }
}

function drawRoad(){
  ctx.globalAlpha=1;ctx.fillStyle="#141819";ctx.fillRect(0,0,w,h);
  const s=factor();
  if(camera.readyState>=2){
    ctx.save();if(onMap)ctx.filter="grayscale(1) brightness(.46)";
    const [x,y]=screen([0,0]);ctx.drawImage(camera,x,y,width*s,height*s);ctx.restore();
  }
  if(onMap||mode==="queues") for(const b of shapes){
    const tone=b.side==="median"?colors.live:colors.other;
    segment(b.ring,tone,1,onMap?.13:.07,true);
    segment(b.ring,tone,1,onMap?.46:.31);
    if(onMap)segment(b.axis,tone,.85,.35);
  }
  if(onMap){
    ctx.setLineDash([5,6]);
    for(const arm of facts.arms)segment(arm.axis,"#cce0da",1.8,.68);
    ctx.setLineDash([]);
    for(const arm of facts.arms){
      const inside=arm.axis.filter(p=>{const [x,y]=screen(p);return x>0&&x<w-48&&y>62&&y<h-5});
      if(inside.length>10&&w>610)label(inside[inside.length-1],arm.name,"#e3ebe9");
    }
  }
}

function drawFlow(){
  for(const j of journeys){
    const n=paths.findIndex(p=>ukey(p)===ukey(j)),u=tracks.get(j.piece)!;
    const pts=u.p.slice(at(u,j.first),at(u,j.last)+1).map(asPoint);
    segment(pts,palette[n],1.35,flow===-1?.34:flow===n?.64:.09);
  }
  for(const [i,p] of paths.entries()){
    if(flow!==-1&&flow!==i)continue;
    const r=2+Math.sqrt(p.count)*.72;
    segment(p.points,"#0e1517",r+2,.85);segment(p.points,palette[i],r);
    point(p.points[0],palette[i],4);tip(p.points,palette[i]);
  }
}
function drawQueues(groups:Group[]){
  for(const g of groups){
    const p=g.full||g.line, color=g.full?colors.full:colors.centres;
    segment(p,"#111",9,.8);segment(p,color,5);
    for(const end of [p[0],p[p.length-1]]){
      if(!g.full){point(end,color,6,1,true);continue}
      const [x,y]=screen(end);
      ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x,y-10);ctx.lineTo(x,y+10);ctx.lineWidth=3;ctx.stroke();
    }
    if(mode==="queues"){
      const middle=p[Math.floor(p.length/2)];
      const offset=layers.get(g.band)?.side==="median"?43:-24;
      label([middle[0],middle[1]+offset/factor()],g.status==="speed conflict"?"Disputed":fmt(g.visible??g.span," m"),color);
    }
  }
}

function drawTrack(u:User,f:number,alpha:number,focus:boolean){
  const i=at(u,f);
  const full=focus||rawLayer();
  const lo=full?0:u.lo,hi=full?u.p.length-1:u.hi;
  const duration=12;
  // A lost head leaves a fading trail of real edges. No projected head
  // or link across a hole, even if the same ID appears in another part.
  if(hi<lo||i<lo||i>=hi+duration||(i>hi&&mode!=="live"))return;
  const p=u.p[Math.min(i,hi)],next=i<hi?u.p[i+1]:null;
  const here:Pair=next?[p[0]+alpha*(next[0]-p[0]),p[1]+alpha*(next[1]-p[1])]:asPoint(p);
  const tone=focus?colors.picked:trips.has(u.piece)?colors.live:colors.other;
  const weight=next?1:1-alpha;
  if(mode!=="queues"){
    // Stroke all edges of the outline before the core; a dark cap drawn
    // over the last segment otherwise reads as a blinking dotted line.
    for(const border of [true,false]){
      for(let j=Math.max(lo,i-duration+1);j<Math.min(i,hi);j++){
        const v=(duration-i+j+1-alpha)/duration;
        const line=[asPoint(u.p[j]),asPoint(u.p[j+1])];
        segment(line,border?"#121916":tone,border?4:2,(border?.52:.96)*v);
      }
      if(next)segment([asPoint(p),here],border?"#121916":tone,border?4:2,border?.52:1);
    }
  }
  if(i>hi)return;
  point(here,tone,focus?6:Math.max(3,Math.min(5,w/270)),weight,!code.map_link[p[2]]);
  if(focus)label(here,"#"+u.id,tone);
  const [x,y]=screen(here);hoverPoints.push({x,y,piece:u.piece});
}

function paint(){
  if(!w||!h)return;
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.lineCap="round";ctx.lineJoin="round";
  hoverPoints=[];
  drawRoad();
  const f=start+Math.floor((tick-start)/stride)*stride;
  const group=currentGroups(f), present=active.get(f)||[];
  const visible=rawLayer()?present:present.filter(u=>at(u,f)>=u.lo&&at(u,f)<=u.hi);
  const focus=mode==="journeys"?selected:inspect;
  if(mode==="flows")drawFlow();
  else {
    if(focus!=null){
      const u=tracks.get(focus)!;
      const line=u.p.map(asPoint);
      segment(line,"#141919",6,.75);segment(line,colors.picked,2.4,.9);
      const j=trips.get(focus);
      if(j){
        const q=line.slice(at(u,j.first),at(u,j.last)+1);
        segment(q,colors.live,3.4);point(q[0],colors.live,4);tip(q,colors.live);
      }
    }
    if(mode==="queues"||mode==="live")drawQueues(group);
    const ids=mode==="queues"?new Set(group.flatMap(g=>g.ids)):null;
    for(const u of mode==="live"?users:visible){
      if(bounded()||u.piece===focus||mode==="journeys"||ids&&!ids.has(u.id))continue;
      drawTrack(u,f,(tick-f)/stride,false);
    }
    if(!bounded()&&focus!=null)drawTrack(tracks.get(focus)!,f,(tick-f)/stride,true);
  }
  if(metricFrame!==f){metricFrame=f;readout(f,visible,group)}
  seek.value=String(tick-start);byId("clock").textContent=clock(tick);
}

function inspectText(u:User,f:number){
  const i=at(u,f),p=u.p[i];
  if(!p)return pair("Track #"+u.id, f<u.first?"Not yet observed":"Last seen "+clock(lastFrame(u)));
  const dir=code.observed_motion[p[5]];
  return pair("Track #"+u.id,code.class_name[p[6]])+
    pair("Road",place(code.map_link[p[2]])||"Unassigned")+
    pair("Evidence",sourceName(code.support[p[3]]))+pair("Position",bandName(code.band[p[4]]))+
    (code.band[p[4]]?pair("1 m / 2 m height test",p[12]?"Same band":"Sensitive"):"")+
    (code.src[p[7]]?pair("Detection",code.src[p[7]]):"")+
    pair("Motion",(motionLabels[dir]||dir)+(p[9]==null?"":" · "+Math.round(p[9])+"°"))+
    pair("Speed",fmt(p[8]," km/h"))+pair("Lat, lon",p[11].toFixed(6)+", "+p[10].toFixed(6));
}
function readout(f:number,visible:User[],groups:Group[]){
  const idx=(f-start)/stride;
  const current=visible.filter(u=>!!code.map_link[u.p[at(u,f)][2]]);
  byId("on").textContent=bounded()?"N/A":String(current.length);
  byId("frame").textContent="Sample "+(idx+1)+" / "+facts.series[0].length+" · Frame "+f;
  const el=byId("bands");let rows="";
  for(const [i,b] of shapes.entries()){
    const [n,speed,speedN,slow]=bounded()?["-",null,0,"-"] as const:facts.series[i][idx];
    const q=groups.filter(g=>g.band===b.id);
    const key=q.reduce((n,g)=>n+g.ids.length,0);
    const amount=q.length?Math.max(...q.map(g=>g.visible??g.span)):null;
    const strongest=q.find(g=>(g.visible??g.span)===amount);
    const caption=strongest?(strongest.visible!=null?"Visible ends":"Centre span"):"";
    rows+='<tr class="'+(i%2?"":"sep ")+(key?"focus":"")+'"><td>'+place(b.link)+
      ' <small>'+proof[b.basis]+'</small></td><td>'+b.side+'</td><td><span>'+n+
      '</span></td><td title="'+speedN+' speed observations">'+fmt(speed)+'</td><td class="wide">'+slow+
      '</td><td>'+key+'</td><td title="'+caption+'">'+fmt(amount," m")+(strongest?.visible===null?"*":"")+'</td></tr>';
  }
  el.innerHTML=rows;
  byId("supportLabel").textContent=bounded()?"Forward tracker IDs only · Centre spans · No retrospective speeds":(mode==="queues"&&!mixed?"Cars and larger":"Mixed traffic")+" · * Centre span only · Speeds exclude missing measurements.";
  byId("mixed").parentElement!.hidden=bounded();
  byId("peak").textContent=bounded()?"Longest centre span":"Longest visible group";
  if(mode==="live"){
    byId("clear").hidden=inspect==null;
    byId("clipParts").hidden=inspect==null;
    byId("toJourney").hidden=inspect==null||!trips.has(inspect);
    const total=(basis:string)=>current.filter(u=>code.support[u.p[at(u,f)][3]]===basis).length;
    byId("liveData").innerHTML=inspect!=null?inspectText(tracks.get(inspect)!,f):
      '<div class="numbers">'+stat("On network",current.length)+stat("In slow groups",groups.reduce((s,g)=>s+g.ids.length,0))+
      stat("On a crossing",current.filter(u=>{const j=trips.get(u.piece);return j&&f>=j.first&&f<=j.last}).length)+'</div>'+
      pair("Main carriageways",String(total("main")))+pair("Side roads",String(total("side motion")))+
      pair("At a gate",String(total("gate only")))+pair("Map prior with motion",String(total("moving prior")))+
      pair("Junction connectors",String(total("connector")))+
      pair(all?"Unmatched · not counted":"Context only · not counted",String(visible.length-current.length));
  }
  if(mode==="journeys"){
    const j=trips.get(selected)!,u=tracks.get(selected)!;
    const leg=(b:string|null,age:number|null,state:string)=>b?bandName(b)+" · "+fmt(age," s from gate"):evidence[state];
    const p=u.p[at(u,f)];
    byId("vehicleData").innerHTML='<div class="numbers">'+stat("Track","#"+u.id)+stat("Gate to gate",fmt((j.last-j.first)/fps," s"))+
      stat("Samples",u.p.length)+'</div>'+pair("Route",place(ukey(j)))+
      pair("Entry",leg(j.in_band,j.in_age_s,j.entry_support))+pair("Exit",leg(j.out_band,j.out_age_s,j.exit_support))+
      pair("Current road",p?place(code.map_link[p[2]])||"Unassigned":"Outside journey")+
      pair("Current band",p?bandName(code.band[p[4]]):"–")+
      pair("Current speed",p?fmt(p[8]," km/h"):"–");
  }
  if(mode==="queues"){
    byId("queueData").innerHTML='<div class="numbers">'+stat("Slow groups",groups.length)+
      stat("Road users",groups.reduce((s,g)=>s+g.ids.length,0))+stat("Visible ends",groups.filter(g=>g.visible!==null).length)+'</div>'+
      groups.map(g=>pair(bandName(g.band),fmt(g.visible??g.span," m")+(g.visible!==null?" visible":" centres"))+
        '<p class="hint">IDs '+g.ids.join(", ")+' · '+(g.boundary?"Near survey limit · ":"")+(method[g.status]||g.status)+'</p>').join("");
  }
}

function refresh(){
  metricFrame=-1;
  pressed(byId("network"),!all);pressed(byId("all"),all);
  pressed(byId("map"),onMap);pressed(byId("photo"),!onMap);
  pressed(byId("mixed"),mixed);pressed(byId("large"),!mixed);
  for(const m of modeList)byId(m+"Panel").hidden=m!==mode;
  document.querySelectorAll<HTMLElement>("[data-mode]").forEach(b=>pressed(b,b.dataset.mode===mode));
  const items=mode==="flows"?[["Individual crossings","#aac9c9"],["Representative paths",colors.live]]:
     mode==="journeys"?[["Observed journey",colors.picked],["Gate to gate",colors.live]]:
     mode==="queues"?[["Visible ends",colors.full],["Centres only",colors.centres]]:
     [["Crossing tracks",colors.live],["Other tracks",colors.other],[all?"Unmatched":"Context",colors.other],["Slow groups",colors.full]];
  byId("key").innerHTML=items.map(([a,c])=>'<span><i class="key" style="'+
    (a==="Context"||a==="Unmatched"?'border-radius:50%;width:9px;height:9px;border:2px solid '+c:'background:'+c)+'"></i>'+a+'</span>').join("");
  paint();
}
function jump(f:number){
  stopAt=null;
  tick=Math.min(end,Math.max(start,Math.round(f)));
  if(ready)camera.currentTime=(tick-start+.01)/fps;
  paint();
}
function pick(piece:number,replay=false){
  const j=trips.get(piece)!;selected=piece;choice.value=String(piece);
  byId("counter").textContent=(choice.selectedIndex+1)+" / "+showList.length;
  byId<HTMLButtonElement>("previous").disabled=byId<HTMLButtonElement>("following").disabled=showList.length<2;
  metricFrame=-1;
  fit();
  jump(j.start);
  if(replay)camera.play().catch(()=>{});
}
function populate(key:string){
  showList=journeys.filter(j=>!key||ukey(j)===key).sort((a,b)=>a.first-b.first);
  choice.replaceChildren(...showList.map(j=>{
    const u=tracks.get(j.piece)!;
    return new Option("#"+u.id+" · "+code.class_name[u.p[at(u,j.first)][6]]+" · "+place(ukey(j)),String(u.piece));
  }));
  routeChoice.value=key;
}
function peak(){
  const group=facts.groups.filter(g=>g.layer===layer()&&(bounded()||g.visible!==null))
         .sort((a,b)=>(b.visible??b.span)-(a.visible??a.span))[0];
  if(group){camera.pause();jump(group.frame)}
}
function switchMode(m:Mode,key="",piece?:number){
  camera.pause();mode=m;inspect=null;stopAt=null;trackInput.value="";trackInput.setCustomValidity("");
  onMap=mode==="flows";fit();
  if(mode==="journeys"){
    populate(key);
    const current=showList.find(j=>j.piece===piece)||showList.find(j=>j.first<=tick&&j.last>=tick)||showList[0];
    pick(current.piece);
  }
  if(mode==="queues"&&!currentGroups(start+Math.floor((tick-start)/stride)*stride).length)peak();
  refresh();
}
function flowList(){
  byId("flowList").replaceChildren();
  for(const [index,p] of paths.entries()){
    const row=document.createElement("button");
    const arrow=byId<HTMLTemplateElement>("arrow").innerHTML;
    row.innerHTML='<span class="routeName">'+place(p.origin)+arrow+place(p.destination)+'</span><span class="bar"><i style="width:'+
      (p.count/paths[0].count*100)+'%;background:'+palette[index]+'"></i></span><b>'+p.count+'</b>';
    row.title="Representative #"+p.id;pressed(row,flow===index);
    row.onclick=()=>{flow=flow===index?-1:index;flowList();paint()};
    byId("flowList").append(row);
  }
  byId("volume").textContent=flow<0?journeys.length+" crossings":"Path #"+paths[flow].id;
}

function resize(){
  w=scene.clientWidth;h=scene.clientHeight;
  dpr=Math.min(2,window.devicePixelRatio||1);scene.width=Math.round(w*dpr);scene.height=Math.round(h*dpr);
  fit();paint();
}
function inspectPart(u:User|null,seekToStart=false){
  camera.pause();
  stopAt=null;
  inspect=u?.piece??null;
  trackInput.setCustomValidity("");
  trackInput.value=u?String(u.id):"";
  if(u){
    const pieces=byTrack.get(u.id)!;
    part.replaceChildren(...pieces.map((v,i)=>new Option(
      "Part "+(i+1)+" / "+pieces.length+" · "+clock(v.first)+(v.p.length>1?" to "+clock(lastFrame(v)):" · One sample"),
      String(v.piece))));
    part.value=String(u.piece);
    byId<HTMLButtonElement>("replayPart").disabled=u.p.length<2;
    if(seekToStart){fit();jump(u.first)}
  }else fit();
  refresh();
}
trackInput.oninput=()=>trackInput.setCustomValidity("");
byId("lookup").onsubmit=e=>{
  e.preventDefault();
  const raw=trackInput.value.trim().replace(/^#/,"");
  if(!raw){inspectPart(null);return}
  const parts=/^\d+$/.test(raw)?byTrack.get(Number(raw)):undefined;
  if(!parts){
    trackInput.setCustomValidity("No such track in this clip.");
    trackInput.reportValidity();
    return;
  }
  const distance=(u:User)=>Math.max(u.first-tick,tick-lastFrame(u),0);
  inspectPart(parts.reduce((a,b)=>distance(b)<distance(a)?b:a),true);
};
part.onchange=()=>inspectPart(tracks.get(+part.value)!,true);
byId("replayPart").onclick=()=>{
  const u=tracks.get(+part.value)!;
  inspectPart(u,true);stopAt=lastFrame(u);
  camera.play().catch(()=>{stopAt=null});
};
byId("network").onclick=()=>{all=false;refresh()};
byId("all").onclick=()=>{all=true;refresh()};
let drag:{x:number;y:number;dx:number;dy:number}|null=null;
scene.onpointerdown=e=>{
  scene.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,dx,dy};scene.classList.add("dragging");
};
scene.onpointermove=e=>{
  if(!drag)return;
  dx=drag.dx+e.clientX-drag.x;dy=drag.dy+e.clientY-drag.y;constrain();paint();
};
scene.onpointercancel=()=>{drag=null;scene.classList.remove("dragging")};
scene.onpointerup=e=>{
  const old=drag;drag=null;scene.classList.remove("dragging");
  if(!old||Math.hypot(e.clientX-old.x,e.clientY-old.y)>5||mode!=="live")return;
  const rect=scene.getBoundingClientRect();
  const d=(p:{x:number;y:number})=>Math.hypot(p.x-e.clientX+rect.left,p.y-e.clientY+rect.top);
  const near=hoverPoints.filter(p=>d(p)<16).sort((a,b)=>d(a)-d(b))[0];
  if(near)inspectPart(tracks.get(near.piece)!);
  else if(inspect!=null)inspectPart(null);
};
byId("clear").onclick=()=>inspectPart(null);
byId("toJourney").onclick=()=>{if(inspect!=null)switchMode("journeys","",inspect)};
byId("smaller").onclick=()=>{zoom=Math.max(1,zoom/1.35);constrain();paint()};
byId("bigger").onclick=()=>{zoom=Math.min(8,zoom*1.35);constrain();paint()};
byId("fit").onclick=()=>{center(width/2,height/2,1);paint()};
byId("photo").onclick=()=>{onMap=false;refresh()};
byId("map").onclick=()=>{onMap=true;refresh()};

function playing(){
  byId("go").hidden=!camera.paused;byId("stop").hidden=camera.paused;
  byId("play").title=camera.paused?"Play":"Pause";byId("play").setAttribute("aria-label",byId("play").title);
}
function toggle(){
  if(!camera.paused){camera.pause();return}
  const j=trips.get(selected)!;
  if(mode==="journeys"&&(tick>=j.end||tick<j.start))jump(j.start);
  else if(tick>=end)jump(start);
  camera.play().catch(()=>{});
}
function step(n:number){
  camera.pause();
  jump(start+(Math.floor((tick-start)/stride)+(n>0?1:((tick-start)%stride?0:-1)))*stride);
}
byId("prev").onclick=()=>step(-1);byId("next").onclick=()=>step(1);byId("play").onclick=toggle;
byId<HTMLSelectElement>("speed").onchange=e=>{camera.playbackRate=+(e.target as HTMLSelectElement).value};
seek.max=String(mediaFrames);
seek.oninput=()=>{camera.pause();jump(start+Number(seek.value))};
byId("endTime").textContent=" / "+clock(end);
camera.onpause=playing;camera.onplay=playing;
camera.onloadedmetadata=()=>{ready=true;jump(tick)};
camera.onloadeddata=paint;camera.onseeked=paint;
camera.onerror=()=>{byId("frame").textContent="Camera unavailable";byId("play").setAttribute("disabled","true")};
function advance(t:number){
  if(camera.seeking||camera.paused)return;
  tick=Math.min(end,start+Math.round(t*fps));
  if(stopAt!=null&&tick>=stopAt){
    camera.pause();jump(stopAt);return;
  }
  if(mode==="journeys"&&tick>=trips.get(selected)!.end){
    camera.pause();jump(trips.get(selected)!.end);return;
  }
  paint();
}
if(typeof camera.requestVideoFrameCallback==="function"){
  const draw:VideoFrameRequestCallback=(_,m)=>{advance(m.mediaTime);camera.requestVideoFrameCallback(draw)};
  camera.requestVideoFrameCallback(draw);
}else{
  const draw=()=>{advance(camera.currentTime);requestAnimationFrame(draw)};requestAnimationFrame(draw);
}
camera.onended=()=>{tick=end;paint();playing()};
document.querySelectorAll<HTMLElement>("[data-mode]").forEach(el=>el.onclick=()=>switchMode(el.dataset.mode as Mode));
routeChoice.replaceChildren(new Option("All movements",""),...paths.map(p=>new Option(place(ukey(p))+" · "+p.count,ukey(p))));
routeChoice.onchange=()=>switchMode("journeys",routeChoice.value);
choice.onchange=()=>{camera.pause();pick(+choice.value)};
const cycle=(sign:number)=>()=>{camera.pause();pick(showList[(choice.selectedIndex+sign+showList.length)%showList.length].piece)};
byId("previous").onclick=cycle(-1);byId("following").onclick=cycle(1);
byId("restart").onclick=()=>pick(selected,true);
byId("inspect").onclick=()=>switchMode("journeys",flow<0?"":ukey(paths[flow]),flow<0?undefined:paths[flow].piece);
queueMode.onchange=()=>{inspect=null;mixed=true;refresh()};
byId("mixed").onclick=()=>{mixed=true;refresh()};
byId("large").onclick=()=>{mixed=false;refresh()};
byId("peak").onclick=peak;
window.addEventListener("keydown",e=>{
  if(e.target instanceof HTMLInputElement||e.target instanceof HTMLSelectElement||e.target instanceof HTMLButtonElement)return;
  if(e.code==="Space"){e.preventDefault();toggle()}
  if(e.key==="ArrowRight")step(1);if(e.key==="ArrowLeft")step(-1);
});
flowList();
ready=camera.readyState>=1;
tick=Math.round((end-start)*.2/stride)*stride+start;
resize();refresh();jump(tick);
new ResizeObserver(resize).observe(scene);
