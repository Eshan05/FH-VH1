import sys
sys.argv.append('--margin')
from discover import *
import subprocess
colors={'median':(220,229,40),'outer':(47,196,255),'edge':(243,243,243),'beyond-edge':(169,99,255)}
ink=(23,20,17)
def text(a,p,t):
    cv2.putText(a,t,p,0,.77,(249,248,245),2,16)
def draw(im,f):
    a=np.full((972,1440,3),ink,np.uint8)
    v=a[70:880]
    v[:]=cv2.resize(im,(1440,810),interpolation=cv2.INTER_AREA)
    inv=np.linalg.inv(mat[f])
    for shape,c in [(line,(242,242,242)),(segment(lo,hi,curb),colors['beyond-edge'])]:
        pts=np.rint(cv2.perspectiveTransform(shape[None]/.375,inv)[0]*.375).astype('int32')
        cv2.polylines(v,[pts],False,ink,4,16)
        cv2.polylines(v,[pts],False,c,2,16)
    for p in k[k.source_frame.eq(f)&k.position.ne('')].itertuples():
        center=round(p.center_x*.375),round(p.center_y*.375)
        side=p.position.endswith('-side')
        color=colors[p.position.removesuffix('-side')]
        cv2.circle(v,center,8,ink,5 if side else -1,16)
        cv2.circle(v,center,7,color,3 if side else -1,16)
    text(a,(25,44),'BANER ROAD    /    Lane and roadside positions')
    text(a,(1230,44),f'{f*1001/30000:.1f} s')
    for x,(name,c) in zip([34,260,448,642],colors.items()):
        cv2.circle(a,(x,927),8,c,-1,16)
        text(a,(x+21,935),name.title())
    text(a,(920,935),'Hollow = side only, not a lane')
    return a
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1440x972','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'positions.mp4')],stdin=subprocess.PIPE)
try:
    for start in [10340,10580]:
        cap.set(1,start)
        for f in range(start,start+150,6):
            if f!=start:
                for _ in range(5):assert cap.grab()
            ok,im=cap.read()
            assert ok
            ff.stdin.write(draw(im,f).tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
