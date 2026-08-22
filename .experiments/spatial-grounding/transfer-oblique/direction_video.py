from direction import *
import subprocess
df=pd.read_csv(out/'direction.csv')
for k,start in [('M',158),('I',310)]:
    for gate in [1.1,-1]:
        z=df[(df.road==k)&(df.gate==gate)&(df.frame*1.001>=start*30)]
        print(k,gate,'runs',sum(z.active&~z.active.shift(fill_value=False)),'first',z[z.active].frame.min()*1.001/30)
data=df.set_index(['road','frame','gate'])
p=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x540','-r','5','-i','-','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'direction.mp4')],stdin=subprocess.PIPE)
samples=[]
for k,ts in [('O',[56,80,90]),('M',[100,174,250]),('I',[314,345,385])]:
    d=np.load(out/(k+'-road.npz'))
    views,mats,roads=d['views'],d['mats'],d['roads']
    if k!='I':roads=roads[:,::-1]
    for t in ts:
        for f in range(t*30-75+3,t*30+75,6):
            i=list(d['frames']).index(f)
            panels=[]
            v,fast=match(profile(roads[i-1]),profile(roads[i]))
            for title,gate in [('Texture only',1.1),('Directional experiment',-1)]:
                b=views[i].copy()
                r=data.loc[k,f,gate]
                mat=np.linalg.inv(mats[i])
                if r.active:
                    poly=transform(mat,np.float32([[0,r.lo*20],[64,r.lo*20],[64,r.hi*20],[0,r.hi*20]]))
                    cv2.polylines(b,[np.int32(poly)],True,(0,195,255),2,16)
                if k!='I':
                    b=cv2.resize(b[130:310,100:340],(640,480))
                    mat=np.array([[640/240,0,-100*640/240],[0,480/180,-130*480/180],[0,0,1]])@mat
                if gate==-1:
                    for y in range(16):
                        cols=np.flatnonzero(fast[y])
                        if len(cols)<2:continue
                        x=12+8*cols[len(cols)//2]
                        a=10+20*y
                        seg=np.float32([[x,a-np.median(v[y,cols])],[x,a]])
                        if k!='I':seg[:,1]=319-seg[:,1]
                        u,w=np.int32(transform(mat,seg))
                        cv2.arrowedLine(b,tuple(u),tuple(w),(255,240,0),2,16,tipLength=.4)
                b=cv2.copyMakeBorder(b,60,0,0,0,0)
                s=f*1.001/30
                cv2.putText(b,title+('   |   Queue' if r.active else '   |   No queue'),(12,24),0,.62,(255,255,255),1,16)
                desc='Intersection' if k=='I' else 'Multi_Road'
                cv2.putText(b,f'{desc}   {int(s//60):02}:{s%60:04.1f}'+(f'    Forward evidence: {r.motion:.0%}' if gate==-1 else ''),(12,49),0,.56,(190,190,190),1,16)
                panels.append(b)
            frame=np.hstack(panels)
            if f==t*30:samples.append(cv2.resize(frame,(480,202)))
            p.stdin.write(frame.tobytes())
p.stdin.close()
assert p.wait()==0
c=cv2.VideoCapture(str(out/'direction.mp4'))
assert c.get(7)==225 and all(c.grab() for _ in range(225))
cv2.imwrite(str(out/'direction.jpg'),np.vstack([samples[i] for i in (1,4,7)]))
