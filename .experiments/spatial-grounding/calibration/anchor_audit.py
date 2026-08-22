"""Compare anchor conventions on exactly the same stabilized detections."""
from scene import root, repo, capfile, cv2, H, transform, np, pd
import subprocess

k=pd.read_csv(repo/'artifacts/l3/approach30/kinematics.csv')
k=k[k.kinematics_valid & ~k.class_name.isin(['person','bicycle'])].copy()
mats={int(a[0]):a[1:].reshape(3,3) for a in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mats[9890]=np.eye(3)
for f,g in k.groupby('source_frame'):
    def ground(prefix):
        return transform(H,transform(mats[f],g[[prefix+'_x',prefix+'_y']]))
    np.testing.assert_allclose(ground('bottom'),transform(H,g[['projection_x','projection_y']]),atol=1e-5)
    k.loc[g.index,'separation_m']=np.linalg.norm(ground('center')-ground('bottom'),axis=1)
print(len(k),k.separation_m.quantile([.5,.95]))
summary=k.groupby('class_name').separation_m.agg(['size','median'])
summary.to_csv(root/'anchors.csv')
print(summary)
cap=cv2.VideoCapture(str(capfile))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','5000/1001','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'anchors.mp4')],stdin=subprocess.PIPE)
try:
    for i in range(40):
        if i:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        # Centre crop at half resolution to make the two points visible.
        view=cv2.resize(im[540:1620,960:2880],(960,540),interpolation=cv2.INTER_AREA)
        colors=[(45,197,255),(216,244,46)]
        for r in k[k.source_frame==9890+i*6].itertuples():
            a,b=np.rint((np.array([[r.bottom_x,r.bottom_y],[r.center_x,r.center_y]])-[960,540])/2).astype(int)
            cv2.line(view,a,b,(10,10,10),3,16)
            for p,color in zip([a,b],colors):
                cv2.circle(view,p,6,(10,10,10),-1,16)
                cv2.circle(view,p,4,color,-1,16)
        view[:46]=18
        for j,title in enumerate(['L2  /  box bottom','L4  /  box centre']):
            cv2.putText(view,title,(30+j*460,32),0,.8,colors[j],2,16)
        ff.stdin.write(view.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
