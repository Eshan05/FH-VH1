from geometry_local import *
import subprocess
df=pd.read_csv(out/'restart.csv')
labels=json.loads((out/'tail_labels.json').read_text())
p=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x540','-r','5','-i','-','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'restart.mp4')],stdin=subprocess.PIPE)
samples=[];count=0
for k,start,times in [('O',0,[24,51,85]),('M',94,[160,185,220]),('I',375,[390,396])]:
    d=np.load(out/(k+'-road.npz'))
    views,mats=d['views'],d['mats']
    rows=df[(df.road==k)&(df.start==start)].set_index(['model','frame'])
    for t in times:
        for f in range(t*30-90,t*30+90,6):
            i=list(d['frames']).index(f)
            panels=[]
            for j,model in enumerate(['bg' if k=='I' else 'raw','saved' if k=='I' else 'bg']):
                b=views[i].copy()
                def line(lo,hi,color):
                    poly=transform(np.linalg.inv(mats[i]),np.float32([[0,lo*20],[64,lo*20],[64,hi*20],[0,hi*20]]))
                    cv2.polylines(b,[np.int32(poly)],True,color,2,16)
                title='Source'
                if model!='raw':
                    r=rows.loc[(model,f)]
                    title=('Stored background' if model=='saved' else 'Fresh background')+('  |  Queue' if r.active else '  |  No queue')
                    if r.active:line(r.lo,r.hi,(0,195,255))
                elif k=='M' and f==t*30:
                    line(*labels[k][str(t)],(255,225,20))
                    title='Approximate visible tail range'
                if k!='I':b=cv2.resize(b[130:310,100:340],(640,480))
                b=cv2.copyMakeBorder(b,60,0,0,0,0)
                s=f*1.001/30
                cv2.putText(b,title,(12,24),0,.65,(255,255,255),1,16)
                desc={'M':'Buildup','I':'Late restart','O':'Opening traffic'}[k]
                cv2.putText(b,f'{desc}   {int(s//60):02}:{s%60:04.1f}',(12,49),0,.56,(190,190,190),1,16)
                panels.append(b)
            frame=np.hstack(panels)
            if f==t*30:samples.append(cv2.resize(frame,(480,202)))
            for _ in range(6 if k=='M' and f==t*30 else 1):
                p.stdin.write(frame.tobytes());count+=1
p.stdin.close()
assert p.wait()==0
c=cv2.VideoCapture(str(out/'restart.mp4'))
assert c.get(7)==count==255 and all(c.grab() for _ in range(count))
cv2.imwrite(str(out/'restart.jpg'),np.vstack([samples[i] for i in (2,4,6)]))
