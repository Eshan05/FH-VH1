from l4_integrated import *
from register import en as local
import subprocess
df=pd.read_csv(dest/'bindings.csv',keep_default_na=False,low_memory=False)
assert len(df)==sum(len(v) for f,v in map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()))
assert not len(df[(df.kind=='person')&(df.band!='unresolved')])
assert np.linalg.norm(local(df[['lon','lat']].values)-df[['east','north']].values,axis=1).max()<.002
def read(name):
    for item in json.loads((dest/(name+'.geojson')).read_text())['features']:
        yield item['properties'],local(item['geometry']['coordinates'])
def screen(x):
    return np.int32(np.round((x-[-62,-36])*[4.6,-4.6]+[400,310]))
def video(name,fps):
    return subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x660','-r',str(fps),'-i','-','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/name)],stdin=subprocess.PIPE)
base=np.full((660,800,3),(26,24,22),np.uint8)
def label(im,text,x,y,color=(240,240,240),size=.53):
    cv2.putText(im,text,(x,y),0,size,color,1,16)
cv2.fillPoly(base,[screen(en(core[:,0]))],(55,53,51))
for r,line in read('geometry'):
    if r['role']=='corridor':
        cv2.fillPoly(base,[screen(line)],(67,64,60))
        cv2.polylines(base,[screen(line)],True,(110,105,97),1,16)
for r,line in read('geometry'):
    if r['role']=='estimated_band':cv2.polylines(base,[screen(line)],False,(125,115,105),1,16)
for k,p in regions.items():
    if k.endswith('in'):
        x,y=screen(en(p[:2])).mean(0).astype(int)
        label(base,k[:2],int(x),int(y),(255,255,255),.6)
paths=list(read('movements'))
for r,line in paths:
    assert len(line)==1+(r['last']-r['first'])//6
    cv2.polylines(base,[screen(line)],False,(97,78,50),1,16)
queues=defaultdict(list)
for r,line in read('queues'):
    assert abs(np.linalg.norm(np.diff(line,axis=0),axis=1).sum()-r['estimated_m'])<.01
    queues[r['frame']].append((r,screen(line)))
full=video('map-full.mp4',25)
preview=video('map-review.mp4',5)
n=0;frames=0;stills=[]
for f,g in df.groupby('frame'):
    b=base.copy()
    a=np.full_like(b,19)
    img=cv2.imread(str(out/'junction'/f'{f}.jpg'))
    a[70:520]=cv2.resize(img,(800,450),interpolation=cv2.INTER_AREA)
    active=g[(g.queue!='')&(g.kind!='person')]
    ids=set(active.id)
    for r,line in paths:
        if r['first']<=f<=r['last']:cv2.polylines(b,[screen(line[:1+(f-r['first'])//6])],False,(255,202,73),2,16)
    for r,line in queues[f]:
        assert set(r['ids'])<=ids
        cv2.polylines(b,[line],False,(0,166,255),8,16)
    for pt in transform(np.linalg.inv(geo),active[['east','north']].values) if len(active) else []:
        cv2.circle(a,tuple(np.int32(pt*.625+[0,70])),6,(0,235,255),2,16)
    g=g[(g.kind!='person')&((g.arm!='outside')|(g.queue!=''))]
    for pt,i,d in zip(screen(g[['east','north']].values),g.id,g.direction):
        cv2.circle(b,tuple(pt),4 if i in ids else 2,(0,255,255) if i in ids else (255,222,155) if d!='unknown' else (170,160,150),-1,16)
    sec=f*1.001/30
    label(a,f'INTERSECTION    /    {int(sec//60):02}:{sec%60:04.1f}',24,43,size=.78)
    label(a,f'{len(g)} visible road users    /    {len(ids)} queue members    /    {len(queues[f])} visible spans',20,562)
    label(a,'Yellow: queue members     Cyan: observed journeys     Grey: unresolved direction',20,600)
    label(a,'Map fit: OpenStreetMap contributors, ODbL  |  Estimated geometry',20,635,(170,170,170),.46)
    label(b,'NORTH UP    /    camera arm labels',20,27)
    label(b,'Orange: projected queue spans between observed centres',20,638,(0,200,255))
    frame=np.hstack([a,b])
    full.stdin.write(frame.tobytes());frames+=1
    if any(abs(f-t*30)<90 for t in [75,205,241,304,326,355,382,396]):
        preview.stdin.write(frame.tobytes());n+=1
    if f in [7230,9780,11880,11964]:
        cv2.imwrite(str(dest/f'frame-{f}.jpg'),frame)
        stills.append(cv2.resize(frame,(720,297)))
for pipe,name,total in [(full,'map-full.mp4',frames),(preview,'map-review.mp4',n)]:
    pipe.stdin.close();assert pipe.wait()==0
    c=cv2.VideoCapture(str(dest/name))
    assert c.get(7)==total and all(c.grab() for _ in range(total))
cv2.imwrite(str(dest/'samples.jpg'),np.vstack(stills))
print(frames,n,sum(bool(q) for q in queues.values()),sum(bool(q) and f*1.001>=9300 for f,q in queues.items()))
