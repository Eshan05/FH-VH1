from pathlib import Path
import numpy as np,cv2
out=Path(__file__).resolve().parent
lines=[((26,628),(485,424)),((90,703),(566,474)),((88,671),(556,461)),
       ((749,273),(1188,4)),((814,302),(1260,34)),((844,315),(1275,59)),
       ((255,12),(500,345)),((220,29),(470,354)),((1032,701),(736,425)),((1100,692),(765,409))]
maps=[]
for p,q in lines:
    d=np.subtract(q,p)
    v=np.array([-d[1],d[0]])/np.linalg.norm(d)
    maps.append(np.linspace(p,q,230)[None]+np.arange(-6,7)[:,None,None]*v)
xy=np.float32(np.hstack(maps))
a=[]
for path in sorted((out/'I').glob("*.jpg"),key=lambda p:int(p.stem)):
    a.append(cv2.remap(cv2.imread(str(path)),xy,None,cv2.INTER_LINEAR).mean(axis=0))
for key,z in zip(['road','side'],[np.uint8(a)[:,:1380].copy(),np.uint8(a)[:,1380:].copy()]):
    for i in range(0,len(a),40):
        cv2.putText(z,str(round(i*.5005)),(0,i+12),0,.4,(0,255,255),1)
    for j in range(230,z.shape[1],230):z[:,j]=0
    cv2.imwrite(str(out/(key+'.jpg')),z)
