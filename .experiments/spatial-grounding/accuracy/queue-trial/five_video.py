import cv2,json,numpy as np,subprocess
from pathlib import Path
from collections import defaultdict
out=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(out/"other-roads.mp4"))
areas=[(1080,940,2800,1908),(440,180,2360,1260),(0,1080,1920,2160),(960,540,2880,1620),(0,0,3840,2160)]
palette=[(90,245,160),(255,210,68),(65,211,255),(244,135,255),(80,136,255)]
cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","1280x780","-r","15","-i","-","-threads","3","-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"five-tracked.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
 for i,(x,y,r,b) in enumerate(areas):
    data=json.loads((out/f"five-{i}.json").read_text())
    rows={int(f):{t:np.array(v) for t,k,*v in batch if k not in ("person","bicycle")} for f,batch in data.items()}
    trails=defaultdict(list)
    seen=set()
    for n in range(75):
        ok,a=cap.read()
        assert ok
        a[0:60,970:]=0
        a[:60,630:970]=0
        t=[128,153,286,42,240][i]+n/15
        cv2.putText(a,f"FastTrack   /   {int(t//60):02}:{t%60:04.1f}",(944,39),0,.7,(150,240,200),2,16)
        cv2.putText(a,"5 Hz   /   interpolated",(652,38),0,.56,(203,204,208),1,16)
        f=n//3*6
        img=a[60:]
        occupied=[]
        for tid,box in rows[f].items():
            if n%3:
                if tid not in rows[f+6]:continue
                box=box+(rows[f+6][tid]-box)*(n%3)/3
            z=(box.reshape(2,2)-[x,y])*[1280/(r-x),720/(b-y)]
            u,v=np.int32(z.mean(axis=0))
            if not (0<=u<1280 and 0<=v<720):continue
            seen.add(tid)
            color=palette[tid%len(palette)]
            h=trails[tid]
            if h and h[-1][0]!=n-1:h.clear()
            h.append((n,(u,v)))
            path=np.int32([p for _,p in h[-25:]])
            cv2.polylines(img,[path],False,(10,18,22),4,16)
            cv2.polylines(img,[path],False,color,2,16)
            cv2.rectangle(img,*np.int32(z),color,1,16)
            cv2.circle(img,(u,v),3,color,-1,16)
            w=9*len(str(tid))+6
            l=max(0,min(1279-w,int(z[0,0])))
            for top in [int(z[0,1])-18,int(z[1,1])+1]:
                if top<0 or top>701 or any(l<j+w0 and j<l+w and abs(k-top)<18 for j,k,w0 in occupied):continue
                occupied.append((l,top,w))
                cv2.rectangle(img,(l,top),(l+w,top+17),(15,20,26),-1)
                cv2.putText(img,str(tid),(l+3,top+13),0,.45,color,1,16)
                break
        proc.stdin.write(a.tobytes())
    print(i,len(seen))
 proc.stdin.close()
 assert proc.wait()==0
cap.release()
