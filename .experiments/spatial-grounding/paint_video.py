import sys
import subprocess
sys.argv.append('--paint')
from discover import *

old=pd.read_csv(root/'flow/tracks.csv',keep_default_na=False).set_index(['source_frame','track_id']).lane
boundaries=[segment(370,668,e[:,:2].mean(1)),segment(lo,hi,split)]
ink=(24,20,17)
white=(247,247,247)
colors={'median':(230,226,40),'outer':(45,194,255),'':(175,175,175)}
def title(img,x,y,text,color=white):
    cv2.putText(img,text,(x,y),0,.79,color,2,16)
def render(f,im):
    a=np.full((704,1600,3),ink,np.uint8)
    crop=cv2.resize(im[:1000,2400:3840],(800,556),interpolation=cv2.INTER_AREA)
    sub=k[(k.source_frame==f)&(k.link=='NW-E')]
    for j,name in enumerate(['Trajectory only','Trajectory + road paint']):
        left=800*j
        view=a[69:625,left:left+800]
        view[:]=crop
        xy=cv2.perspectiveTransform(boundaries[j][None]/.375,np.linalg.inv(mat[f]))[0]
        pts=np.rint((xy-[2400,0])*[800/1440,.556]).astype('int32')
        cv2.polylines(view,[pts],False,ink,5,16)
        cv2.polylines(view,[pts],False,white,2,16)
        count=total=0
        for r in sub.itertuples():
            x,y=round((r.center_x-2400)*800/1440),round(r.center_y*.556)
            if not (0<=x<800 and 0<=y<556):continue
            lane=r.lane if j else old[f,r.track_id]
            total+=1
            count+=bool(lane)
            cv2.circle(view,(x,y),9,ink,-1,16)
            cv2.circle(view,(x,y),6,colors[lane],-1,16)
        title(a,left+24,44,name)
        title(a,left+537,44,f'{count} / {total} labelled')
    a[69:625,798:802]=ink
    for x,(key,color) in zip([34,284,524],colors.items()):
        cv2.circle(a,(x,665),8,color,-1,16)
        title(a,x+22,674,key.title() or 'Unresolved')
    title(a,842,674,'NW approach   /   Eastbound')
    title(a,1370,674,f'{f*1001/30000:.1f} s')
    return a

cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x704','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison.mp4')],stdin=subprocess.PIPE)
try:
    for start in (9980,10280,10580):
        cap.set(1,start)
        for f in range(start,start+150,6):
            if f!=start:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            ff.stdin.write(render(f,im).tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
