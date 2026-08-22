from pathlib import Path
import cv2,numpy as np,sys
out=Path(__file__).resolve().parent
key,area,start,step,n=sys.argv[1:]
areas={'far':(50,177,750,240),'bend':(650,170,970,312),'main':(400,270,800,720),'NW':(710,0,1280,370),'SE':(0,295,620,720),'cross':(320,150,920,600)}
x,y,r,b=areas[area]
a=[]
for i in range(int(n)):
    t=float(start)+float(step)*i
    im=cv2.imread(str(out/key/f'{round(t*2)*15}.jpg'))[y:b,x:r].copy()
    cv2.putText(im,str(t),(1,17),0,.48,(0,255,255),1,16)
    a.append(im)
cols=1 if area=='far' else 3
cv2.imwrite(str(out/'detail.jpg'),np.vstack([np.hstack(a[i:i+cols]) for i in range(0,len(a),cols)]))
