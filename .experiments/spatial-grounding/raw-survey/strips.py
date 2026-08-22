from pathlib import Path
import numpy as np,cv2,sys
out=Path(__file__).resolve().parent
key=sys.argv[1]
def sample(im,line):
    a,b=np.array(line)
    d=b-a
    n=np.array([-d[1],d[0]])/np.linalg.norm(d)
    xy=np.linspace(a,b,300)[None]+np.arange(-3,4)[:,None,None]*n
    return cv2.remap(im,xy.astype('float32'),None,cv2.INTER_LINEAR).mean(0)
lines={'M':[
((533,710),(685,342)),((591,710),(709,342)),
((20,220),(558,201)),((40,230),(558,209)),((911,221),(930,177))],
'I':[((0,638),(493,425)),((78,706),(562,495)),((780,267),(1179,0)),((871,306),(1279,46)),((340,75),(538,330))]}
rows=[]
for f in sorted((out/key).glob('*.jpg'),key=lambda p:int(p.stem)):
    im=cv2.imread(str(f))
    rows.append(np.vstack([sample(im,l) for l in lines[key]]))
img=np.uint8(rows)
for i in range(0,len(rows),40):
    cv2.putText(img,str(round(i*.5005)),(0,i+12),0,.4,(0,255,255),1)
for j in range(300,1500,300):img[:,j]=0
cv2.imwrite(str(out/(key+'strip.jpg')),img)
