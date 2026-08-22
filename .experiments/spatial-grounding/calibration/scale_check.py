"""Test a single scale factor without sharing endpoints between fit and test."""
import itertools
import subprocess
from scene import root, repo, C, H, transform, capfile, cv2, np, pd

marks = pd.read_csv(root/'checks.csv')
assert len(marks)==4 and marks.landmark.is_unique
a,b = [transform(np.linalg.inv(C),marks[cols]) for cols in (['x','y'],['ref_x','ref_y'])]
def length(p,ij):
    i,j=ij
    return np.linalg.norm(p[i]-p[j])

rows=[]
for pair in itertools.combinations(range(4),2):
    test=sorted(set(range(4))-set(pair))
    factor=length(b,pair)/length(a,pair)
    raw,ref=length(a,test),length(b,test)
    label=lambda indices: ''.join('ABCD'[i] for i in indices)
    rows.append([label(pair),label(test),factor,raw,ref,abs(raw-ref),abs(raw*factor-ref)])
df=pd.DataFrame(rows,columns='fit check scale projected reference before after'.split())
print(df.round(3).to_string(index=False))
print(df[['before','after']].median())
df.to_csv(root/'scale_check.csv',index=False)
mats={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mats[9890]=np.eye(3)
cap=cv2.VideoCapture(str(capfile))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','10000/1001','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'scale.mp4')],stdin=subprocess.PIPE)
try:
    for i in range(90):
        if i:
            for _ in range(2):
                assert cap.grab()
        ok,frame=cap.read()
        assert ok
        pts=transform(np.linalg.inv(H@mats[9890+i*3]),a)/4
        frame=cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
        frame[:65]=frame[447:]=(22,22,22)
        row=df.iloc[[0,1,2][i//30]]
        def title(s,x,y,color=(240,240,240)):
            cv2.putText(frame,s,(x,y),0,.64,color,1,cv2.LINE_AA)
        title('Scale transfer test   /   Approximate satellite landmarks, not surveyed distances',20,40)
        for j,(pair,color) in enumerate([(row.fit,(55,201,255)),(row.check,(205,237,55))]):
            p,q=[tuple(np.rint(pts['ABCD'.index(c)]).astype(int)) for c in pair]
            for col,w in [((10,10,10),6),(color,3)]:
                cv2.line(frame,p,q,col,w,16)
            for c,(x,y) in zip(pair,[p,q]):
                cv2.circle(frame,(x,y),13,(15,15,15),-1,16)
                title(c,x-6,y+7,color)
            title((f'Fit {pair}: {row.scale:.2f}x' if not j else f'Test {pair}: {row.projected:.1f} m projected, {row.reference:.1f} m satellite'),20+240*j,479,color)
        title(f'Test distance mismatch:  {row.before:.1f} m before  /  {row.after:.1f} m after scaling',20,518)
        ff.stdin.write(frame.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
