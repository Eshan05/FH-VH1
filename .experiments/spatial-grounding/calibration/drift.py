from register import *
import subprocess
# Handpicked pavement/curb check patches, NOT registration inputs.
probes=np.array([[140,604],[351,495],[482,426],[531,548],[502,507],[760,440],[778,452],[489,299],[996,165],[1035,87],[450,604],[299,405]])*3.2
ref=transform(H,probes)
mat={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mat[9890]=np.eye(3)
cap=cv2.VideoCapture(str(capfile))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x600','-r','5000/1001','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'roads.mp4')],stdin=subprocess.PIPE)
rows=[]
try:
    for i in range(150):
        f=9890+i*6
        if i:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        now=tel.iloc[(tel.time_seconds-f*1001/30000).abs().argmin()]
        ht=homography(now)
        ht[:2]+=en([now.longitude,now.latitude])[:,None]*ht[2]
        if i%5==0:
            gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            if i==0:base=gray
            for j,(x,y) in enumerate(probes.round().astype(int)):
                patch=base[y-24:y+25,x-24:x+25]
                search=gray[y-104:y+105,x-104:x+105]
                s=cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
                _,q,_,(u,v)=cv2.minMaxLoc(s)
                s[max(v-6,0):v+7,max(u-6,0):u+7]=0
                if q<.8 or q-s.max()<.06:continue
                pt=[[x+u-80,y+v-80]]
                rows.append([f,j,q,*[np.linalg.norm(transform(h,pt)[0]-ref[j]) for h in (ht,H@mat[f])]])
        if i not in range(0,25) and i not in range(125,150):continue
        a=np.full((600,1600,3),(24,20,18),np.uint8)
        small=cv2.resize(im,(800,450),interpolation=cv2.INTER_AREA)
        for j,h in enumerate([H@mat[f],M@H@mat[f]]):
            view=a[70:520,j*800:j*800+800]
            view[:]=small
            for _,key,line in pair+[side]:
                pts=transform(np.linalg.inv(h),line)/4.8
                c=(43,198,249) if j==0 else (206,241,57)
                cv2.polylines(view,[np.int32(pts)],False,(20,16,12),4,16)
                cv2.polylines(view,[np.int32(pts)],False,c,2,16)
            cv2.putText(a,['Telemetry + stabilization','Same projection + road fit'][j],(22+j*800,46),0,.91,(245,245,245),2,16)
        cv2.putText(a,f'{f*1001/30000:.1f} s    /    OSM road centrelines, not lane boundaries',(22,569),0,.78,(240,240,240),2,16)
        cv2.putText(a,'Map: OpenStreetMap contributors',(1100,569),0,.78,(240,240,240),2,16)
        ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
d=pd.DataFrame(rows,columns=['frame','patch','correlation','telemetry','stabilized'])
d.to_csv(root/'drift.csv',index=False)
print(d.groupby('patch').size())
print(d[d.frame>9890][['telemetry','stabilized']].quantile([.5,.95,1]))
