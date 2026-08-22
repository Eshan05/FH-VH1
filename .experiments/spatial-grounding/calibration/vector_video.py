from vector_scale import profile, pd, np, root, pair, transform
from scene import cv2, capfile, repo, H
import subprocess
df=pd.read_csv(root/'vector_sections.csv')
scales=df.groupby(['scale','arm']).mismatch.median().unstack().idxmin()
mats={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mats[9890]=np.eye(3)
cap=cv2.VideoCapture(str(capfile))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','960x640','-r','10000/1001','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'vector.mp4')],stdin=subprocess.PIPE)
try:
    for i in range(90):
        if i:
            for _ in range(2):assert cap.grab()
        ok,frame=cap.read()
        assert ok
        out=np.full((640,960,3),20,np.uint8)
        view=out[50:590]
        view[:]=cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
        for j,(label,s,color) in enumerate([('Original',1.,(40,209,255)),(scales.index[i//45]+' fit',scales.iloc[i//45],(215,248,42))]):
            h=np.linalg.inv(profile(s)[0]@H@mats[9890+3*i])
            for _,_,line in pair:
                pts=np.int32(transform(h,line)/4)
                cv2.polylines(view,[pts],False,(10,10,10),5,16)
                cv2.polylines(view,[pts],False,color,2,16)
            cv2.putText(out,f'{label}: {s:.2f}x',(24+j*424,34),0,.83,color,2,16)
        cv2.putText(out,'Carriageway centrelines  /  OpenStreetMap contributors',(22,622),0,.68,(220,220,220),1,16)
        ff.stdin.write(out.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
