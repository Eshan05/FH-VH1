from arms import *
from junction_continuity import Continuity
continuity=Continuity()
from collections import defaultdict,deque
import subprocess
df=pd.read_csv(out/'junction_flags.csv',keep_default_na=False)
arr=pd.read_csv(out/'arrival.csv',keep_default_na=False,dtype={'ids':str})
assert df[['arm','frame']].equals(arr[['arm','frame']])
df['seen']=arr.ids
df['paired']=arr['count']>=2
df['simul']=df.groupby('frame').paired.transform('sum')
print('simultaneous pairs',df[df.simul>=2].frame.nunique())
byframe=dict(tuple(df.groupby('frame')))
tr=defaultdict(lambda:deque(maxlen=9))
def movie(name,rate):
    return subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x832','-r',str(rate),'-i','-','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)
full=movie('continuous-full.mp4',25)
short=movie('continuous-review.mp4',5)
close=movie('continuous-close.mp4',5)
times=[50,150,204,237,287,310,338,365,388,396]
n=0;stills=[]
for f,obs in map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()):
    groups=continuity.step(f,obs)
    for i,kind,x,y in obs:
        if tr[i] and tr[i][-1][0]!=f-6:tr[i].clear()
        tr[i].append((f,int(x),int(y)))
    if f<60:continue
    b=cv2.imread(str(out/'junction'/f'{f}.jpg'))
    g=byframe[f]
    ids={int(i) for s in g.seen for i in s.split()}
    for r in g.itertuples():
        if r.paired:ids.update(groups.get(r.arm,()))
    for i,kind,x,y in obs:
        pts=np.int32([a[1:] for a in tr[i]])
        if len(pts)>1 and np.linalg.norm(pts[-1]-pts[0])>5:
            cv2.polylines(b,[pts],False,(255,210,50),2,16)
            cv2.circle(b,tuple(pts[-1]),3,(255,210,50),-1,16)
        if i in ids:cv2.circle(b,tuple(pts[-1]),10,(0,245,255),3,16)
    for name,(x,y) in zip(['UR','LL','UL','LR'],[(1080,90),(300,535),(370,185),(907,572)]):
        cv2.rectangle(b,(x-6,y-22),(x+36,y+5),(20,20,20),-1)
        cv2.putText(b,name,(x,y),0,.7,(255,255,255),2,16)
    b=cv2.copyMakeBorder(b,0,112,0,0,0,value=(18,18,18))
    def label(txt,x,y,c=(235,235,235),size=.55):
        cv2.putText(b,txt,(x,y),0,size,c,1,16)
    sec=f*1.001/30
    label(f'{int(sec//60):02}:{sec%60:04.1f}   INTERSECTION',12,748)
    label('Track trails',260,748,(255,210,50))
    label('Slowed pairs after approach',420,748,(0,245,255))
    label('Raw = unverified texture / grouping flag',807,748,(170,175,180))
    for j,r in enumerate(g.itertuples()):
        x=j*160+12
        label(r.arm,x,782)
        label(('Raw' if r.flag else '-')+'   '+('Pair' if r.paired else '-'),x,810,(0,245,255) if r.paired else (170,175,180))
    full.stdin.write(b.tobytes())
    if f>=11400:
        crop=cv2.resize(b[208:520,510:990],(1280,832))
        close.stdin.write(crop.tobytes())
        if f==11964:cv2.imwrite(str(out/'continuous-frame.jpg'),crop)
    if any(abs(f-t*30)<90 for t in times):
        short.stdin.write(b.tobytes());n+=1
    if f in [t*30 for t in times]:
        cv2.imwrite(str(out/f'continuous-{f//30}.jpg'),b)
        stills.append(cv2.resize(b,(384,250)))
for p,name,count in [(full,'continuous-full.mp4',1986),(short,'continuous-review.mp4',n),(close,'continuous-close.mp4',96)]:
    p.stdin.close()
    assert p.wait()==0
    c=cv2.VideoCapture(str(out/name))
    assert c.get(7)==count and all(c.grab() for _ in range(count))
print('frames',n)
cv2.imwrite(str(out/'continuous-samples.jpg'),np.vstack([np.hstack(stills[i:i+2]) for i in [2,6,8]]))
