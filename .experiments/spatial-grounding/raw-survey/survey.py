from pathlib import Path
import cv2,numpy as np
out=Path(__file__).resolve().parent
cv2.setNumThreads(2)
for key,name in [('M','Multi_Road'),('I','Intersection')]:
    c=cv2.VideoCapture(f'artifacts/originals/{name}_Merged.MP4')
    fps=c.get(5)
    n=int(c.get(7))
    (out/key).mkdir(exist_ok=True)
    sheet=[]
    total=np.zeros((225,400,3),np.float32)
    count=0
    for i in range(n):
        ok,a=c.read()
        if not ok:raise EOFError(i)
        if i%15==0 or i==n-1:
            cv2.imwrite(str(out/key/f'{i}.jpg'),cv2.resize(a,(1280,720),interpolation=cv2.INTER_AREA))
        total+=cv2.resize(a,(400,225))
        count+=1
        if (i+1)%150==0 or i==n-1:
            b=np.uint8(total/count)
            cv2.putText(b,str(round((i-count+1)/fps)),(3,18),0,.55,(0,255,255),2)
            sheet.append(b)
            count=0
            total.fill(0)
            if len(sheet)==16 or i==n-1:
                sheet.extend([np.zeros_like(b)]*(16-len(sheet)))
                cv2.imwrite(str(out/f'{key}{i//2400}.jpg'),np.vstack([np.hstack(sheet[j:j+4]) for j in range(0,16,4)]))
                print(key,i,flush=True)
                sheet=[]
    print(key,n,fps,c.read()[0],flush=True)
    c.release()
