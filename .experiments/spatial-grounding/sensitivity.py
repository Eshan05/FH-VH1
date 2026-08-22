"""Run from FH-VH1. Fixed image probes, not surveyed road points."""
import sys, subprocess
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
from video_intelligence.l2 import ProjectionConfig,parse_telemetry,nearest_telemetry,project_ground_points
cfg=ProjectionConfig()
sets=[('Intersection',Path('artifacts/l3/verified/intersection.srt'),[(240,396),(488,295),(840,80)]),
      ('Multi_Road',root/'multi.srt',[(434,460),(500,301),(385,153)])]
frames=np.arange(3596,3746,6)
def project(df):
    a=project_ground_points(df,cfg)
    assert a.projection_valid.all()
    return a[['ground_east_m_raw','ground_north_m_raw']].to_numpy()
results=[]
for name,path,pts in sets:
    telemetry=parse_telemetry(path,cfg)
    df=nearest_telemetry(pd.DataFrame([(i,f,f*1001/30000,x*4,y*4) for i,(x,y) in enumerate(pts) for f in frames],columns=['track_id','frame','time_seconds','bottom_x','bottom_y']),telemetry)
    baseline=project(df)
    df['one_pixel_m']=np.linalg.norm(project(df.assign(bottom_y=df.bottom_y+1))-baseline,axis=1)
    df['pitch_step_m']=np.linalg.norm(project(df.assign(gimbal_pitch_deg=df.gimbal_pitch_deg+0.1))-baseline,axis=1)
    df['video']=name
    results.append(df)
    print(name,len(telemetry),df.gimbal_pitch_deg.median(),df.groupby('track_id')[['one_pixel_m','pitch_step_m']].median())
pd.concat(results).to_csv(root/'probes.csv',index=False)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1440x744','-r','5000/1001','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(root/'sensitivity.mp4')],stdin=subprocess.PIPE)
def text(im,s,x,y,size=.75,c=(245,245,245)):
    cv2.putText(im,s,(x,y),0,size,c,2,cv2.LINE_AA)
try:
    for (name,_,pts),df in zip(sets,results):
        cap=cv2.VideoCapture(f'artifacts/originals/{name}_Merged.MP4')
        cap.set(1,int(frames[0]))
        for f in frames:
            if f!=frames[0]:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            panel=np.full((744,1440,3),21,np.uint8)
            panel[94:634,:960]=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
            text(panel,name.replace('_',' ')+'    /    '+f'{f*1001/30000:.1f} s',24,58,1)
            text(panel,'Projected shift in metres',981,130,.91)
            text(panel,'Probe       +1 px down      +0.1 deg pitch',981,186,.63)
            for r in df[df.frame==f].itertuples():
                i=r.track_id
                x,y=pts[i]
                y+=94
                color=[(233,226,62),(40,214,255),(160,115,255)][i]
                cv2.circle(panel,(x,y),11,(0,0,0),5)
                cv2.circle(panel,(x,y),11,color,3)
                cv2.rectangle(panel,(x+13,y-17),(x+49,y+15),(21,21,21),-1)
                text(panel,'ABC'[i],x+21,y+8,.85,color)
                row=253+i*85
                text(panel,'ABC'[i],993,row,1,color)
                text(panel,f'{r.one_pixel_m:.3f}',1100,row,.85)
                text(panel,f'{r.pitch_step_m:.3f}',1280,row,.85)
            text(panel,'Fixed image points, not tracks',982,530,.7)
            text(panel,'Flat ground assumed',982,568,.7)
            text(panel,'Sensitivity test only. Neither shift is a measured location error.',25,698,.9)
            ff.stdin.write(panel.tobytes())
        cap.release()
finally:
    ff.stdin.close()
    assert ff.wait()==0
