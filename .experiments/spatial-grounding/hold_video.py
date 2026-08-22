import cv2,subprocess,json
from pathlib import Path
import numpy as np,pandas as pd
marks=json.loads(Path('hold/marks.json').read_text())
ink=(22,19,16)
def text(im,x,y,msg,size=.68):
    cv2.putText(im,msg,(x,y),0,size,(245,245,245),2,16)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x600','-r','5000/1001','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','hold/validation.mp4'],stdin=subprocess.PIPE)
try:
    for name,refs in marks.items():
        out=Path('hold')/name
        ox,oy=(700,385) if name=='Intersection' else (800,715)
        tables=[pd.read_csv(out/(n+'.csv')) for n in ['original','motion']]
        checks=pd.read_csv(out/'audit.csv')
        for i in range(25):
            im=cv2.imread(str(out/f'{i}.jpg'))
            pad=0 if name=='Intersection' else 160
            crop=cv2.resize(im[oy:oy+330,ox-pad:ox-pad+570],(800,464),interpolation=cv2.INTER_CUBIC)
            a=np.full((600,1600,3),ink,np.uint8)
            for j,d in enumerate(tables):
                c=(55,197,255) if not j else (197,239,62)
                v=a[66:530,j*800:j*800+800]
                v[:]=crop
                text(a,24+j*800,42,['FastTrack','Motion linking'][j],.84)
                text(a,542+j*800,42,['Intersection','Distant road'][int(bool(pad))])
                for p in d[d.frame==6*i].itertuples():
                    x,y=round((p.x+pad)*800/570),round(p.y*464/330)
                    if not (0<=x<800 and 0<=y<464):continue
                    for color,w in [(ink,5),(c,2)]:
                        cv2.circle(v,(x,y),13,color,w,16)
                        cv2.putText(v,str(p.id),(min(x+13,745),max(y-10,20)),0,.62,color,w,16)
                for key,positions in refs.items():
                    if i%6 or not positions[i//6]:continue
                    x,y=positions[i//6]
                    cv2.circle(v,(round((x+pad)*800/570),round(y*464/330)),3,(255,255,255),-1,16)
            a[66:530,798:802]=ink
            text(a,24,573,'White dot = manual check')
            text(a,820,573,'IDs are local to each tracker' if not pad else 'Watch the ID changes: 5 to 18 and 12 to 16')
            ff.stdin.write(a.tobytes())
finally:
    ff.stdin.close()
    assert ff.wait()==0
