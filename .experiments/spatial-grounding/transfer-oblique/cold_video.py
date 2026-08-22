from geometry_local import *
import subprocess
bg=pd.read_csv(out/'restart.csv').query("model=='bg'").set_index(['road','start','frame'])
candidate=pd.read_csv(out/'wide.csv').query("threshold==0.35").set_index(['road','start','frame'])
p=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x540','-r','5','-i','-','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'cold.mp4')],stdin=subprocess.PIPE)
samples=[]
for k,start,ts in [('O',0,[40,68,83]),('M',94,[170,200]),('I',375,[378,392])]:
    d=np.load(out/(k+'-road.npz'))
    views,mats=d['views'],d['mats']
    for t in ts:
        for f in range(t*30-90,t*30+90,6):
            i=list(d['frames']).index(f)
            panels=[]
            for title,table in [('Fresh background',bg),('No background | road texture',candidate)]:
                b=views[i].copy()
                r=table.loc[k,start,f]
                if r.ready and r.active:
                    poly=transform(np.linalg.inv(mats[i]),np.float32([[0,r.lo*20],[64,r.lo*20],[64,r.hi*20],[0,r.hi*20]]))
                    cv2.polylines(b,[np.int32(poly)],True,(0,195,255),2,16)
                if k!='I':b=cv2.resize(b[130:310,100:340],(640,480))
                b=cv2.copyMakeBorder(b,60,0,0,0,0)
                s=f*1.001/30
                state='Warming up' if not r.ready else 'Queue' if r.active else 'No queue'
                cv2.putText(b,title+'   /   '+state,(12,24),0,.62,(255,255,255),1,16)
                desc='Passing traffic' if k=='O' and f>=68*30 else {'O':'Possible release','M':'Buildup','I':'Late restart'}[k]
                cv2.putText(b,f'{desc}   {int(s//60):02}:{s%60:04.1f}',(12,49),0,.56,(190,190,190),1,16)
                panels.append(b)
            frame=np.hstack(panels)
            if f==t*30:samples.append(cv2.resize(frame,(480,202)))
            p.stdin.write(frame.tobytes())
p.stdin.close()
assert p.wait()==0
c=cv2.VideoCapture(str(out/'cold.mp4'))
assert c.get(7)==210 and all(c.grab() for _ in range(210))
cv2.imwrite(str(out/'cold.jpg'),np.vstack([samples[i] for i in (2,5,6)]))
for t in [0,94,165,215,255,276,312,345,375]:
    a=candidate.reset_index().query("start==@t and ready")
    z=a[a.frame>=(t+12)*30]
    if t==0:z=z[z.frame>=68*30]
    if t in [94,276]:z=z[z.frame*1.001<(143 if t==94 else 294)*30]
    print(t,len(z),z.active.sum(),bg.reset_index().query("start==@t and frame in @z.frame").active.sum())
