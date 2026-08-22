from geometry_local import *
import subprocess
df=pd.read_csv(out/'intersection_split.csv').set_index(['mode','frame'])
p=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x1040','-r','5','-i','-','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'intersection_split.mp4')],stdin=subprocess.PIPE)
samples=[]
for clip,ts in [('early-I',[248,269]),('I-road',[303,318,345,357,371,394])]:
    d=np.load(out/(clip+'.npz'))
    views,mats=d['views'],d['mats']
    for t in ts:
        for f in range(t*30-72,t*30+75,6):
            i=list(d['frames']).index(f)
            panels=[]
            for mode,title in [('raw','Intersection'),('whole','Whole road + motion'),('halves','Split + motion'),('texture','Split texture only')]:
                b=views[i].copy()
                if mode!='raw':
                    r=df.loc[mode,f]
                    title+='   /   '+('Queue' if r.active else 'No queue')
                    for j,(lo,hi) in enumerate([(r.lo0,r.hi0),(r.lo1,r.hi1)]):
                        if hi-lo<3:continue
                        x=j*32;y=64 if mode=='whole' else x+32
                        poly=transform(np.linalg.inv(mats[i]),np.float32([[x,lo*20],[y,lo*20],[y,hi*20],[x,hi*20]]))
                        cv2.polylines(b,[np.int32(poly)],True,(0,195,255) if not j else (255,220,40),2,16)
                else:
                    s=f*1.001/30
                    title+=f'   {int(s//60):02}:{s%60:04.1f}'
                b=cv2.copyMakeBorder(b,40,0,0,0,0)
                cv2.putText(b,title,(12,27),0,.68,(255,255,255),1,16)
                panels.append(b)
            frame=np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])])
            if f==t*30:samples.append(cv2.resize(frame,(320,260)))
            p.stdin.write(frame.tobytes())
p.stdin.close()
assert p.wait()==0
c=cv2.VideoCapture(str(out/'intersection_split.mp4'))
assert c.get(7)==200 and all(c.grab() for _ in range(200))
cv2.imwrite(str(out/'intersection_split.jpg'),np.hstack([samples[i] for i in (2,4,6)]))
for m in ['whole','halves','texture']:
    a=df.loc[m].query("frame*1.001>=9300").active
    print(m,a.sum(),(a&~a.shift(fill_value=False)).sum())
