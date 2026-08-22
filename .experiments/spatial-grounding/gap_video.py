from pathlib import Path
import cv2,subprocess
import numpy as np,pandas as pd
ink=(23,20,18)
def label(im,s,x,y,c=(245,245,245)):
    cv2.putText(im,s,(x,y),0,.78,c,2,16)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1440x652','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','gap/replay.mp4'],stdin=subprocess.PIPE)
try:
    for name,cx,cy,title in [('Multi_Road',953,800,'Distant road'),('Intersection',1304,437,'Behind the sign'),('Fresh',1640,137,'Passing the pole')]:
        out=Path('gap')/name
        src=out if name=='Fresh' else Path('hold')/name
        offset=np.array([800,715] if name=='Multi_Road' else [700,385])
        d=pd.read_csv(src/'motion.csv')
        z=pd.read_csv(out/'joined.csv')
        pairs=pd.read_csv(out/'joins.csv')
        selected=pairs[pairs.before.isin([5,12,29,27])]
        active=d.id.isin(set(selected.before)|set(selected.after))
        for i in range(25):
            im=cv2.imread(str(src/f'{i}.jpg'))
            crop=cv2.resize(im[cy-130:cy+130,cx-180:cx+180],(720,520),interpolation=cv2.INTER_CUBIC)
            a=np.full((652,1440,3),ink,np.uint8)
            for j,t in enumerate([d,z]):
                color=(50,192,255) if not j else (197,239,62)
                label(a,['Before','Reconnected'][j],22+720*j,42,color)
                v=a[65:585,j*720:j*720+720]
                v[:]=crop
                for p in t[active & t.frame.eq(i*6)].itertuples():
                    x,y=np.rint((offset+[p.x,p.y]-[cx-180,cy-130])*2).astype(int)
                    if not (0<=x<720 and 0<=y<520):continue
                    for col,w in [(ink,6),(color,2)]:
                        cv2.circle(v,(x,y),22,col,w,16)
                        cv2.putText(v,str(p.id),(min(667,x+23),max(26,y-16)),0,.84,col,w,16)
            a[65:585,718:722]=ink
            label(a,title,22,628)
            label(a,'Selected riders only   /   No filled frames',833,628)
            ff.stdin.write(a.tobytes())
finally:
    ff.stdin.close()
    assert ff.wait()==0
