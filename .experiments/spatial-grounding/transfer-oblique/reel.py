from geometry_local import *
import subprocess
cv2.setNumThreads(2)
proc=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1280x600","-r","10","-i","-","-threads","3","-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"transfer.mp4")],stdin=subprocess.PIPE)
def label(a,s,x,y,color=(245,245,245)):
    cv2.putText(a,s,(x,y),0,.56,color,1,16)
samples=[]
for key,name,times in [("M","Multi_Road",[100,152,189,215,300]),("I","Intersection",[282,304,312,321,327])]:
    c=cv2.VideoCapture(f"artifacts/originals/{name}_Merged.MP4")
    D=data(key)
    q=pd.read_csv(out/(key+"-groups.csv"),dtype={"ids":str})
    if key=="I":q=q[q.band.str.startswith("NW-E/paint",na=False)]
    members={f:set(map(int," ".join(g.ids).split())) for f,g in q.groupby("source_frame")}
    x,y,w,h=(2600,490,280,210) if key=="M" else (2240,0,1600,1200)
    def pt(a):return tuple(np.int32(np.round((a-[x,y])*640/w)))
    for t in times:
        c.set(1,t*30-60)
        for f in range(t*30-60,t*30+60,6):
            ok,a=c.read()
            assert ok
            for _ in range(5):c.grab()
            H,n,e,p,d=D[f]
            b=np.full((600,1280,3),20,np.uint8)
            b[54:534,:640]=cv2.resize(a[y:y+h,x:x+w],(640,480),interpolation=cv2.INTER_AREA if key=="I" else cv2.INTER_CUBIC)
            z=b[54:534,640:]
            z[:]=b[54:534,:640]
            if key=="M":polys=[transform(np.linalg.inv(H),quad)]
            else:polys=[transform(np.linalg.inv(mapping(key,H)),poly) for band,poly in stream(key).lanes if band.key.startswith("NW-E/paint")]
            for poly in polys:cv2.polylines(z,[np.array(list(map(pt,poly)))],True,(200,150,130),1,16)
            ids=members.get(f,set())
            for point in d:cv2.circle(z,pt(point),2,(0,180,255),-1,16)
            for r in p.itertuples():
                hit=r.track_id in ids
                cv2.circle(z,pt(np.array([r.x,r.y])),7 if hit else 4,(80,255,95) if hit else (255,215,0),2 if hit else 1,16)
            if f==t*30 and t!=327:
                for point in refpoints(key,t):cv2.drawMarker(z,pt(point),(255,255,255),cv2.MARKER_CROSS,12,1,16)
            sec=f*1.001/30
            label(b,f"{name}   {int(sec//60):02}:{sec%60:04.1f}    |    Native crop enlarged" if key=="M" else f"{name}   {int(sec//60):02}:{sec%60:04.1f}    |    Raw approach",18,34)
            label(b,f"Queue members: {len(ids)}    |    "+("Reference instant" if f==t*30 and t!=327 else "Bounded replay"),660,34)
            for j,(txt,col) in enumerate([("Detection",(0,180,255)),("Tracked",(255,215,0)),("Queued",(80,255,95)),("+ Visible reference at freeze",(255,255,255))]):label(b,txt,[18,180,330,482][j],572,col)
            if key=="I":label(b,"Left of tile excluded from scoring",940,572)
            if f==t*30:samples.append(cv2.resize(b,(480,225)))
            for _ in range(12 if f==t*30 else 2):proc.stdin.write(b.tobytes())
    c.release()
proc.stdin.close()
assert proc.wait()==0
c=cv2.VideoCapture(str(out/"transfer.mp4"))
assert int(c.get(7))==500
assert sum(c.grab() for _ in range(500))==500
cv2.imwrite(str(out/"reel.jpg"),np.vstack([np.hstack(samples[i:i+2]) for i in range(0,10,2)]))
