from members_I import *
import subprocess
p=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x540','-r','5','-i','-','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'members_I.mp4')],stdin=subprocess.PIPE)
d=np.load(out/'I-road.npz')
views,mats=d['views'],d['mats']
D=data('extended')
df=pd.read_csv(out/'extended-members.csv',keep_default_na=False).set_index('frame')
samples=[]
for t in [285,304,315,326,339,352,372,390]:
    for f in range(t*30-90,t*30+90,6):
        i=list(d['frames']).index(f)
        r=df.loc[f]
        panels=[]
        for title,ids,active,tail in [('CausalLine + split texture',prior.get(f,set()),r.texture,r.texture_tail),('Observed groups + texture',set(map(int,r.ids.split())),r.support,r.member_tail)]:
            b=views[i].copy()
            mat=np.linalg.inv(mats[i])
            if active and tail!='':
                line=np.int32(transform(mat,np.float32([[0,float(tail)],[64,float(tail)]])))
                cv2.line(b,*line,(0,195,255),3,16)
            for v in D[f][3].itertuples():
                if v.track_id in ids:
                    center=tuple(np.int32(raw(np.array([v.x,v.y]))))
                    cv2.circle(b,center,6,(70,255,70),2,16)
            if f==t*30:
                for pt in labels['marks'][str(t)]:
                    point=transform(mat,np.array([pt])/1.5)[0]
                    cv2.drawMarker(b,tuple(np.int32(point)),(255,255,255),cv2.MARKER_CROSS,13,2,16)
            b=cv2.copyMakeBorder(b,60,0,0,0,0)
            sec=f*1.001/30
            cv2.putText(b,title+('   |   Queue' if active else '   |   No queue'),(12,24),0,.62,(255,255,255),1,16)
            cv2.putText(b,f'{int(sec//60):02}:{sec%60:04.1f}   {len(ids)} members     + reference     amber: tail proxy',(12,49),0,.53,(210,210,210),1,16)
            panels.append(b)
        frame=np.hstack(panels)
        if f==t*30:samples.append(cv2.resize(frame,(480,202)))
        for _ in range(6 if f==t*30 else 1):p.stdin.write(frame.tobytes())
p.stdin.close()
assert p.wait()==0
c=cv2.VideoCapture(str(out/'members_I.mp4'))
assert c.get(7)==280 and all(c.grab() for _ in range(280))
cv2.imwrite(str(out/'members_I.jpg'),np.vstack([samples[i] for i in (2,3,6)]))
