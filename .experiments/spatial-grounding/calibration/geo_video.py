"""Round-trip the exported road-fit GeoJSON against the stored camera and frame transforms."""
from collections import defaultdict
import json
import subprocess
from register import root,repo,transform,en,np,pd,cv2,capfile,pair,side
from mapview import roads,C

cv2.setNumThreads(3)
doc=json.loads((root/'road-fit.geojson').read_text())
meta=doc['calibration']
T=np.array(meta['pixel_to_local_en'])
inv=np.linalg.inv(T)
by_frame=defaultdict(list)
all_xy=[]
for g in doc['features']:
    m=g['properties']
    line=np.array(g['geometry']['coordinates']).reshape(-1,2)
    xy=en(line)
    all_xy.extend(xy)
    frames=range(m['first_frame'],m['last_frame']+1,m['stride'])
    assert len(line)==len(frames)
    for i,f in enumerate(frames):
        by_frame[f].append((m['track'],xy[max(0,i-10):i+1]))

mat={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
mat[meta['reference_frame']]=np.eye(3)
expected=pd.read_csv(root.parent/'class-flow/tracks.csv').set_index(['source_frame','track_id'])
assert len(expected)==sum(map(len,by_frame.values()))
assert expected.index.is_unique and expected.index.isin([(f,i) for f,g in by_frame.items() for i,_ in g]).all()

# Camera-oriented metric plane: rotation and uniform scale only, no perspective stretch.
width,height=832,468
left,right=transform(T,[[0,1080],[3840,1080]])
axis=(right-left)/np.linalg.norm(right-left)
rot=np.array([axis,[axis[1],-axis[0]]])
plane=np.array(all_xy)@rot.T
scale=np.min(([width,height]-np.array([36,38]))/np.ptp(plane,axis=0))
center=(plane.min(0)+plane.max(0))/2
def pixel(xy):
    return np.rint((xy@rot.T-center)*scale+[width/2,height/2]).astype(np.int32)
def text(im,s,x,y,size=.72,color=(242,246,246)):
    cv2.putText(im,s,(x,y),0,size,color,2,16)

base=np.full((height,width,3),(34,30,28),np.uint8)
for pts,kind in roads.values():
    if kind in ('residential','service','unclassified','tertiary','primary'):
        world=transform(np.linalg.inv(C),pts)
        cv2.polylines(base,[pixel(world)],False,(53,49,47),2,16)
for _,_,line in pair+[side]:
    cv2.polylines(base,[pixel(line)],False,(113,110,102),3,16)
arrow=rot@np.array([0,1])
cv2.arrowedLine(base,(768,78),tuple(np.rint([768,78]+arrow*36).astype(int)),(180,184,184),2,16,tipLength=.3)
text(base,'N',760,35,.61)
palette=[(204,242,66),(46,197,253),(247,169,206),(130,241,168),(90,132,255),(251,207,117)]
def annotate(image,points,color,r):
    pts=np.int32(points)
    if len(pts)>1:
        cv2.polylines(image,[pts],False,(28,20,15),4,16)
        cv2.polylines(image,[pts],False,color,2,16)
    cv2.circle(image,pts[-1],r+2,(20,15,10),-1,16)
    cv2.circle(image,pts[-1],r,color,-1,16)

if __name__=='__main__':
    path=root/'road-replay.mp4'
    if path.exists():raise FileExistsError(path)
    cap=cv2.VideoCapture(str(capfile))
    cap.set(1,min(by_frame))
    proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1664x600','-r','5000/1001','-i','-','-c:v','libx264','-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    errors=[]
    try:
        prev=min(by_frame)-1
        for f in sorted(by_frame):
            for _ in range(prev+1,f):assert cap.grab()
            ok,im=cap.read()
            if not ok:raise IOError('Missing frame')
            prev=f
            panel=np.full((600,1664,3),(22,19,17),np.uint8)
            a,b=panel[68:536,:width],panel[68:536,width:]
            a[:]=cv2.resize(im,(width,height),interpolation=cv2.INTER_AREA)
            a[:51,:180]=20
            b[:]=base
            to_raw=np.linalg.inv(mat[f])@inv
            for i,trail in by_frame[f]:
                color=palette[int(i)%len(palette)]
                raw=transform(to_raw,trail)
                row=expected.loc[(f,i)]
                errors.append(np.linalg.norm(raw[-1]-[row.center_x,row.center_y]))
                annotate(a,np.rint(raw*width/3840),color,3)
                annotate(b,pixel(trail),color,4)
            text(panel,f'Intersection   /   {f*1001/30000:.1f} s    /    {len(by_frame[f])} tracks',26,45,.94)
            text(panel,'Baner Road    /    Experimental projection',width+19,45,.94)
            text(panel,'Matching colours   /   2 s trails   /   No road snapping',26,577,.79)
            text(panel,'Road centrelines: OpenStreetMap contributors',width+19,577,.79)
            proc.stdin.write(panel.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        assert proc.wait()==0
    print('4K pixel centre differences vs input:',len(errors),np.percentile(errors,[50,95,99,100]))
