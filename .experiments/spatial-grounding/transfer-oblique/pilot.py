from geometry_local import *
from audit import score
import subprocess
zoom={f:np.array(p).reshape(-1,2) for f,size,p in map(json.loads,(out/"zoom.jsonl").read_text().splitlines())}
assert len(zoom)==252,len(zoom)
video="robust" if "--robust" in sys.argv else "pilot"
proc=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1280x540","-r","5","-i","-","-threads","3","-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/(video+".mp4"))],stdin=subprocess.PIPE)
samples=[];results=[]
for k,ts in [('M',[110,175,235,285]),('I',[289,344,370,393])]:
    d=np.load(out/(k+'-road.npz'))
    views,mats=d['views'],d['mats']
    D=data('M' if k=='M' else 'extended')
    offset=np.array([2540,400] if k=='M' else [2240,0])
    scale=1 if k=='M' else 2.5
    for fn in ['reference','extra']:
        for t,pts in json.loads((out/(fn+'.json')).read_text())[k].items():
            f=int(t)*30
            i=list(d['frames']).index(f)
            a=np.array(pts).reshape(-1,2)
            if fn=='reference':a=(refpoints(k,int(t))-offset)/scale
            elif k=='M':a=a/2+[120,150]
            else:a=a*1.6
            if len(a):
                v=transform(mats[i],a)
                a=a[np.all((v>=0)&(v<[64,320]),axis=1)&(a[:,0]>=(0 if k=='M' else 128))]
            r=7 if k=='M' else 16
            base=(D[f][-1]-offset)/scale
            results.append([k,fn,t,len(a),score(a,base,r),score(a,zoom[f],r) if k=='M' else None])
    tables=[pd.read_csv(out/(k+'-'+n+'.csv')).query('threshold==0.18').set_index('frame') for n in ['occupancy','robust' if video=='robust' else 'persistent']]
    for t in ts:
        for f in range(t*30-60,t*30+60,6):
            i=list(d['frames']).index(f)
            im=views[i]
            panels=[]
            for j,tab in enumerate(tables):
                b=im.copy()
                z=tab.loc[f]
                if z.queue:
                    poly=transform(np.linalg.inv(mats[i]),np.float32([[0,z.lo*20],[64,z.lo*20],[64,z.hi*20],[0,z.hi*20]]))
                    cv2.polylines(b,[np.int32(poly)],True,(30,200,255),2,16)
                if k=='M' and video=='pilot':
                    p=D[f][-1]-offset if j==0 else zoom[f]
                    for pt in p:cv2.circle(b,tuple(np.int32(pt)),2,(255,255,0),1,16)
                    b=cv2.resize(b[130:310,100:340],(640,480))
                if k=='M' and video=='robust':
                    b=cv2.resize(b[130:310,100:340],(640,480))
                b=cv2.copyMakeBorder(b,60,0,0,0,0)
                s=f*1.001/30
                title=(['Native','Adaptive crop'][j]+' detections  |  ') if k=='M' and video=='pilot' else ''
                title+=['Section occupancy','Variability adjusted' if video=='robust' else 'Pixel persistence'][j]
                cv2.putText(b,title,(12,23),0,.59,(255,255,255),1,16)
                cv2.putText(b,f"{k}  {int(s//60):02}:{s%60:04.1f}   "+('Queue flagged' if z.queue else 'No queue'),(12,49),0,.58,(30,200,255),1,16)
                panels.append(b)
            frame=np.hstack(panels)
            proc.stdin.write(frame.tobytes())
            if f==t*30:samples.append(cv2.resize(frame,(480,202)))
proc.stdin.close()
assert proc.wait()==0
c=cv2.VideoCapture(str(out/(video+'.mp4')))
assert c.get(7)==160 and all(c.grab() for _ in range(160))
cv2.imwrite(str(out/(video+'.jpg')),np.vstack(samples[::2]))
df=pd.DataFrame(results,columns='road set t marks native zoom'.split())
df.to_csv(out/'pilot.csv',index=False)
print(df.groupby(['road','set']).sum(numeric_only=True))
