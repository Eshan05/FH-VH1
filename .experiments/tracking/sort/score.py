from cases import *
from labels import labels
import subprocess
import sys,os
raw=Path.cwd()
if '--aligned' in sys.argv:os.chdir('aligned')
methods={'fasttrack':'FastTrack','botsort':'BoT-SORT','ocsort':'OC-SORT','deepocsort':'Deep OC-SORT','strong++':'StrongSORT++'}
def iou(a,b):
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return overlap/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-overlap)
def txt(img,t,x,y,c=(244,244,244)):
    cv2.putText(img,t,(x,y),0,.74,c,2,16)
stats=[]
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1536x896','-r','2','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','compare.mp4'],stdin=subprocess.PIPE)
for j,(name,fs,x,y,w,h) in enumerate(cases):
    d=json.loads(Path(name+'.json').read_text())
    scale=np.array([256/w,180/h]*2)
    matches={k:[] for k in methods}
    for f,g in zip(fs,labels[j]):
        crop=cv2.resize(cv2.imread(str(raw/f'{j}-{f}.png')),(512,360))
        panels=[]
        for key,title in [('ref',['Motorcycle','White car','Truck','Bus'][j]),*methods.items()]:
            a=np.full((448,512,3),22,np.uint8)
            v=a[44:404]
            v[:]=crop
            txt(a,title,16,30)
            txt(a,f'Frame {f}',359,30)
            if key=='ref':
                boxes=[(1,0,np.array(g))]
                detail='Manual target'
            else:
                boxes=[]
                for fr,i,c,*box in d[key]:
                    if fr!=f:continue
                    b=(np.array(box)-[x,y,x,y])*scale
                    s=iou(b,np.array(g))
                    if s>=.5:boxes.append((s,i,b))
                boxes.sort(key=lambda b:-b[0])
                matches[key].append([i for s,i,b in boxes])
                detail='  '.join(f'ID {i}' for s,i,b in boxes) or 'No match at IoU 0.50'
            color=(235,235,235) if key=='ref' else (210,234,60) if len(boxes)==1 else (50,150,255)
            for s,i,b in boxes:
                r=np.rint(2*b).astype(int)
                cv2.rectangle(v,tuple(r[:2]),tuple(r[2:]),color,3)
            txt(a,detail,16,434,color)
            panels.append(a)
        ff.stdin.write(np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]).tobytes())
    for k,L in matches.items():
        best=[m[0] for m in L if m]
        stats.append(dict(case=j,tracker=k,hits=len(best),changes=sum(a!=b for a,b in zip(best,best[1:])),duplicates=sum(len(m)>1 for m in L),ids=L))
        print(j,k,' '.join('/'.join(map(str,m)) or '-' for m in L))
ff.stdin.close()
assert ff.wait()==0
Path('metrics.json').write_text(json.dumps(stats,indent=2))
