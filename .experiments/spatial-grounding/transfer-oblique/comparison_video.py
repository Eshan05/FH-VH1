from geometry_local import *
import subprocess
cv2.setNumThreads(2)
proc=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1280x960","-r","10","-i","-","-threads","3","-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"comparison.mp4")],stdin=subprocess.PIPE)
samples=[]
frames=0
for key,name,times in [("M","Multi_Road",[130,165,255,300]),("I","Intersection",[282,304,321,327,350,380,397])]:
    c=cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
    D=data("M" if key=="M" else "extended")
    q=pd.read_csv(out/(key+"-compare-groups.csv"),dtype={"ids":str})
    if key=="M":q=q[(q.width==10.5)&(q.length==40)]
    groups={(model,f):set(map(int," ".join(g.ids).split())) for (model,f),g in q.groupby(["model","frame"])}
    refs=json.loads((out/"reference.json").read_text())[key]
    x,y,w,h=(2600,490,280,210) if key=="M" else (2240,0,1600,1200)
    def pt(a):return tuple(np.int32(np.round((a-[x,y])*640/w)))
    lanes=stream(key).lanes
    for t in times:
        c.set(1,t*30-60)
        for f in range(t*30-60,t*30+60,6):
            ok,a=c.read()
            assert ok
            for _ in range(5):c.grab()
            H,n,e,p,d=D[f]
            base=cv2.resize(a[y:y+h,x:x+w],(640,480),interpolation=cv2.INTER_AREA if key=="I" else cv2.INTER_CUBIC)
            b=np.tile(base,(2,2,1))
            sec=f*1.001/30
            polys=[transform(np.linalg.inv(mapping(key,H)),poly) for band,poly in lanes if key=="M" or band.key.startswith("NW-E/paint")]
            for i,(model,title) in enumerate([("raw",f"{name}  {int(sec//60):02}:{sec%60:04.1f}   + reference"),("Q0","QueueStream 0"),("Q1","QueueStream 1"),("CL","CausalLine")]):
                u,v=i%2*640,i//2*480
                z=b[v:v+480,u:u+640]
                if i:
                    ids=groups.get((model,f),set())
                    title+=f"    {len(ids)} queued"
                    for poly in polys:cv2.polylines(z,[np.array(list(map(pt,poly)))],True,(180,140,120),1,16)
                    for r in p.itertuples():
                        hit=r.track_id in ids
                        cv2.circle(z,pt(np.array([r.x,r.y])),7 if hit else 3,(40,255,60) if hit else (255,220,20),3 if hit else 1,16)
                elif f==t*30 and str(t) in refs:
                    for point in refpoints(key,t):cv2.drawMarker(z,pt(point),(255,255,255),cv2.MARKER_CROSS,14,2,16)
                z[:34]=20
                cv2.putText(z,title,(12,24),0,.63,(245,245,245),1,16)
                if i:
                    cv2.putText(z,"tracks",(456,24),0,.55,(255,220,20),1,16)
                    cv2.putText(z,"queue",(540,24),0,.55,(40,255,60),1,16)
            if f==t*30:samples.append(cv2.resize(b,(320,240)))
            for _ in range(12 if f==t*30 else 2):
                proc.stdin.write(b.tobytes())
                frames+=1
    c.release()
proc.stdin.close()
assert proc.wait()==0
c=cv2.VideoCapture(str(out/"comparison.mp4"))
assert int(c.get(7))==frames==550 and all(c.grab() for _ in range(frames))
cv2.imwrite(str(out/"comparison.jpg"),np.vstack([np.hstack(samples[i:i+3]) for i in (2,5,8)]))
