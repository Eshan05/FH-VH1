import cv2,numpy as np,sys
from pathlib import Path
out=Path(__file__).resolve().parent
start,step,n=map(int,sys.argv[1:4])
x,y,w=map(int,sys.argv[4:])
z=[]
for t in range(start,start+step*n,step):
    a=cv2.imread(str(out/'I'/f'{t*30}.jpg'))
    b=cv2.resize(a[y:y+round(w*.6),x:x+w],(320,192),interpolation=cv2.INTER_AREA)
    cv2.putText(b,str(t),(5,16),0,.5,(0,255,255),1)
    z.append(b)
cv2.imwrite(str(out/'tiles.jpg'),np.vstack([np.hstack(z[j:j+4]) for j in range(0,len(z),4)]))
