from pathlib import Path
import cv2,subprocess
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
out=root/'rider-flow'
old=pd.read_csv(root.parents[1]/'artifacts/l3/approach30/kinematics.csv')
new=pd.read_csv(out/'tracks.csv')
tables=[old[old.kinematics_valid&old.class_name.eq('motorcycle')],new[new.class_name.eq('motorcycle')]]
events=[pd.read_csv(out/(n+'-gate.csv')) for n in ['before','after']]
ink=(25,21,18)
white=(246,246,246)
def text(a,s,x,y,c=white):
    cv2.putText(a,s,(x,y),0,.8,c,2,16)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x744','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'crossings.mp4')],stdin=subprocess.PIPE)
try:
    for start in (10340,10580):
        for f in range(start,start+150,6):
            a=np.full((744,1600,3),ink,np.uint8)
            crop=cv2.resize(cv2.imread(str(root/'small'/f'{f}.jpg')),(800,600),interpolation=cv2.INTER_AREA)
            for j,d in enumerate(tables):
                color=(50,192,255) if not j else (197,239,62)
                left=j*800
                text(a,['Original L4','Motion + gap repair'][j],left+22,43,color)
                v=a[66:666,left:left+800]
                v[:]=crop
                gate=events[j]
                passed=gate[gate.frame.between(start,f)]
                text(a,f'{len(passed)} crossings',left+598,43)
                for y in range(125,600,18):
                    cv2.line(v,(431,y),(431,y+10),ink,5,16)
                    cv2.line(v,(431,y),(431,y+10),white,2,16)
                for r in d[d.source_frame==f].itertuples():
                    x,y=round(r.center_x*.625),round((r.center_y-1200)*.625)
                    if not (0<=x<800 and 0<=y<600):continue
                    for c,w in [(ink,5),(color,2)]:
                        cv2.circle(v,(x,y),17,c,w,16)
                        cv2.putText(v,str(r.track_id%10000),(min(x+18,744),max(y-13,22)),0,.61,c,w,16)
                text(a,f'Left: {sum(passed.direction=="E")}     Right: {sum(passed.direction=="W")}',left+22,715)
                text(a,f'{f*1001/30000:.1f} s',left+635,715)
            a[66:666,798:802]=ink
            ff.stdin.write(a.tobytes())
finally:
    ff.stdin.close()
    assert ff.wait()==0
