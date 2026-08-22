from height import projection,fit_height,pose,pair,side,transform,np,root
from scene import capfile,repo,cv2
import subprocess
mats={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mats[9890]=np.eye(3)
cap=cv2.VideoCapture(str(capfile))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1280x468','-r','5000/1001','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'height.mp4')],stdin=subprocess.PIPE)
heights=[pose.relative_altitude_m,fit_height(2560,0,0)]
try:
    for i in range(40):
        if i:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        frame=np.full((468,1280,3),20,np.uint8)
        for j,h in enumerate(heights):
            v=frame[54:414,640*j:640*(j+1)]
            v[:]=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
            v[:43,:170]=20
            mat=np.linalg.inv(mats[9890+i*6])@projection(2560,h)[:,[0,1,3]]
            color=[(50,191,250),(207,250,70)][j]
            for _,_,line in pair+[side]:
                for a,b in zip(line,line[1:]):
                    if np.any(np.column_stack(([a,b],np.ones(2)))@mat[2]<=0):continue
                    points=np.int32(transform(mat,[a,b])/6)
                    for w,c in [(4,(0,0,0)),(2,color)]:cv2.line(v,*points,c,w,16)
            cv2.putText(frame,('Relative altitude' if not j else 'Main road fit')+f'   /   {h:.1f} m',(640*j+18,37),0,.92,color,2,16)
        cv2.putText(frame,'OpenStreetMap contributors   /   Fixed GPS, heading and focal length',(18,451),0,.8,(230,230,230),1,16)
        ff.stdin.write(frame.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
