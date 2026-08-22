from scene import capfile,pd,cv2,np,root
import subprocess
d=pd.read_csv(root/'approach30_fleet.csv').query("prior=='base'").merge(pd.read_csv(root/'approach30_anchors.csv'),left_on=['run','frame'],right_on=['run','source_frame'])
s=d.groupby('run').agg(depth=('depth','median'),speed=('speed','median'),n=('frame','size'))
choices=s[(s.n>=25)&(s.speed>2)].sort_values('depth')
print(choices)
ids=choices.index[[0,len(choices)//2,-1]]
assert len(set(ids))==3
cap=cv2.VideoCapture(str(capfile))
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','5000/1001','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'fleet.mp4')],stdin=subprocess.PIPE)
try:
    for idx in ids:
        g=d[d.run==idx].sort_values('frame')
        start=int(g.frame.iloc[len(g)//2])-42
        cap.set(1,start)
        for i in range(15):
            if i:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            hit=g[g.frame==start+i*6]
            if not len(hit):continue
            r=hit.iloc[0]
            mid=np.array([(r.x1+r.x2)/2,(r.y1+r.y2)/2])
            x,y=np.clip(np.rint(mid-[320,150]).astype(int),[0,0],[3200,1860])
            out=np.full((540,960,3),20,np.uint8)
            view=out[50:500]
            view[:]=cv2.resize(im[y:y+300,x:x+640],(960,450))
            for j,(size,color,label) in enumerate([([r.width_px,r.height_px],(45,197,255),'Projected 4.1 m cuboid'),([r.x2-r.x1,r.y2-r.y1],(216,244,46),'Observed detection')]):
                a,b=np.rint((mid-[x,y]+np.array([[-.5],[.5]])*size)*1.5).astype(int)
                cv2.rectangle(view,a,b,(0,0,0),4,16)
                cv2.rectangle(view,a,b,color,2,16)
                cv2.putText(out,label,(20+480*j,34),0,.8,color,2,16)
            cv2.putText(out,f'Track {int(r.track)}    /    {r.time:.1f} s    /    Box ratio {r.factor:.2f}x    /    Not a speed correction',(18,526),0,.65,(245,245,245),1,16)
            ff.stdin.write(out.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
