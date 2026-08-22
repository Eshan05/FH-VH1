from pathlib import Path
import sys,cv2,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
repo=root.parents[2]
sys.path.insert(0,str(repo))
from video_intelligence import l2
cfg=l2.ProjectionConfig()
tel=l2.parse_telemetry(repo/'artifacts/l3/verified/intersection.srt',cfg)
pose=tel.iloc[(tel.time_seconds-329.996).abs().argmin()]
def homography(pose):
    src=np.float32([[0,0],[3840,0],[3840,2160],[0,2160]])
    p=l2.project_ground_points(pd.DataFrame(src,columns=['bottom_x','bottom_y']),cfg,pose)
    return cv2.getPerspectiveTransform(src,p[['ground_east_m_raw','ground_north_m_raw']].to_numpy('float32'))
H=homography(pose)
def transform(h,p):
    return cv2.perspectiveTransform(np.asarray(p,float).reshape(1,-1,2),h)[0]
centre=transform(H,[[1920,1080]])[0]
C=np.diag([6.,-6.,1.])
C[:2,2]=512-centre*[6,-6]
capfile=repo/'artifacts/originals/Intersection_Merged.MP4'
if __name__=='__main__':
    import urllib.request
    cap=cv2.VideoCapture(str(capfile))
    cap.set(1,9890)
    ok,im=cap.read()
    cap.release()
    assert ok
    cv2.imwrite(str(root/'ortho.jpg'),cv2.warpPerspective(im,C@H,(1024,1024)))
    lat=np.radians(pose.latitude)
    size=256*2**19
    origin=np.array([(pose.longitude+180)/360,(1-np.arcsinh(np.tan(lat))/np.pi)/2])*size
    ppm=size/(2*np.pi*6378137*np.cos(lat))
    x0,y0=np.floor((origin+centre*[ppm,-ppm])/256).astype(int)-1
    def tile(x,y):
        dst=root/f'{x}-{y}.jpg'
        if not dst.exists():
            url=f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/19/{y}/{x}'
            with urllib.request.urlopen(url,timeout=12) as r:buf=r.read()
            assert cv2.imdecode(np.frombuffer(buf,np.uint8),1).shape==(256,256,3)
            dst.write_bytes(buf)
        return cv2.imread(str(dst))
    grid=np.vstack([np.hstack([tile(x,y) for x in range(x0,x0+3)]) for y in range(y0,y0+3)])
    M=np.diag([ppm,-ppm,1.])
    M[:2,2]=origin-[256*x0,256*y0]
    cv2.imwrite(str(root/'sat.jpg'),cv2.warpPerspective(grid,C@np.linalg.inv(M),(1024,1024)))
    print(C)
