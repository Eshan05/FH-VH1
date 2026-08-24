"""Overlay three frozen centreline predictions against Multi Road. Markers are evaluation only."""
import subprocess
from camera_fit import multi_file
from transfer import f,road_h,pose,root,np,pd,altitude,controls,map_pose,middle
from scene import cv2,transform

width,height=1536,864
cv2.setNumThreads(3)
cv2.setRNGSeed(0)
models=[('Relative',pose.relative_altitude_m,(64,187,255)),
        ('Terrain',altitude,(255,135,208)),('Both arms',road_h,(185,249,42))]
curves=[middle(h,map_pose(f,h)) for _,h,_ in models]
summary=pd.read_csv(root/'transfer_results.csv').set_index('model').loc[['relative','terrain','joint_main']]

def motion(base,img,features):
    y,ok,_=cv2.calcOpticalFlowPyrLK(base,img,features,None,winSize=(21,21),maxLevel=3)
    back,rev,_=cv2.calcOpticalFlowPyrLK(img,base,y,None,winSize=(21,21),maxLevel=3)
    keep=(ok.ravel()>0)&(rev.ravel()>0)&(np.linalg.norm(back-features,axis=2).ravel()<.6)
    mat,mask=cv2.findHomography(features[keep],y[keep],cv2.RANSAC,1.25)
    if mat is None or mask.sum()<100:
        raise RuntimeError('Not enough static matches')
    actual=transform(mat,features[keep])
    errors=np.linalg.norm(actual-y[keep].reshape(-1,2),axis=1)[mask.ravel()>0]
    scale=np.diag([2.,2.,1.])
    return scale@mat@np.linalg.inv(scale),int(mask.sum()),float(2*np.median(errors))

def label(img,txt,x,y,size=1.,color=(241,244,244),thickness=2):
    cv2.putText(img,txt,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)

def draw(frame,i,H):
    # Both crops show the same road, time, optical transfer and elevation profile.
    bend=i<30
    name,region,box,pts=('Bend','bend',(1620,486,1384),controls[6:]) if bend else (
        'Straight','straight',(1010,1060,1824),controls[:6])
    x,y,w=box
    s=width/w
    crop=np.array([[s,0,-s*x],[0,s,-s*y],[0.,0.,1.]])
    img=cv2.warpPerspective(frame,crop@np.linalg.inv(H),(width,height))
    for line,(_,_,c) in zip(curves,models):
        uv=transform(crop,line)
        for seg in np.split(uv,np.where(np.diff(line[:,1])>1)[0]+1):
            for color,stroke in [((14,21,23),9),(c,5)]:
                cv2.polylines(img,[np.rint(seg).astype(np.int32)],False,color,stroke,16)
    for loc in np.rint(transform(crop,pts)).astype(int):
        cv2.circle(img,tuple(loc),11,(8,14,14),7,16)
        cv2.circle(img,tuple(loc),11,(255,255,255),4,16)
    out=np.full((height+192,width,3),(24,21,18),np.uint8)
    out[129:129+height]=img
    label(out,f'{name}   /   Median offset to {len(pts)} divider marks at frame 0',32,44,1.06)
    for j,(title,h,c) in enumerate(models):
        value=summary.iloc[j][region+'_nearest_px']
        x=35+j*496
        cv2.line(out,(x,92),(x+39,92),c,6,16)
        label(out,f'{title} {h:.1f} m: {value:.0f} px',x+53,102,.95,c)
    label(out,'Multi Road   /   White rings: visual checks   /   Map: OpenStreetMap contributors',30,height+171,.91)
    return out

if __name__=='__main__':
    path=root/'elevation.mp4'
    if path.exists():raise FileExistsError(path)
    cap=cv2.VideoCapture(str(multi_file))
    proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',
        f'{width}x{height+192}','-r','5000/1001','-i','-','-c:v','libx264','-threads','3',
        '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    rows=[]
    try:
        for i in range(55):
            if i:
                for _ in range(5):assert cap.grab()
            ok,frame=cap.read()
            if not ok:raise IOError('Video ended early')
            gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(1920,1080),interpolation=cv2.INTER_AREA)
            if i==0:
                base=gray
                mask=np.zeros_like(base)
                mask[150:,:]=255
                features=cv2.goodFeaturesToTrack(base,2400,.005,13,mask=mask)
            H,n,error=motion(base,gray,features)
            rows.append((i*6,n,error))
            proc.stdin.write(draw(frame,i,H).tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        assert proc.wait()==0
    d=pd.DataFrame(rows,columns=['frame','inliers','median_reprojection_px'])
    d.to_csv(root/'elevation_motion.csv',index=False)
    print(d.agg(['min','median','max']))
