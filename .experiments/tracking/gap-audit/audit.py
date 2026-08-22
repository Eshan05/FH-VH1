import csv, collections, pathlib, subprocess, cv2, numpy as np
out=pathlib.Path(__file__).parent
root=pathlib.Path('artifacts/l3/approach30')
rows=collections.defaultdict(list)
for r in csv.DictReader(open(root/'lanes/assignments.csv')):
    rows[int(r['track_id'])].append(r)
seen={(int(r['track_id']),int(r['source_frame'])) for r in csv.DictReader(open(root/'kinematics.csv'))}
def center(r):
    return np.array([float(r['center_x']),float(r['center_y'])])
gaps=[]
for i,rs in rows.items():
    if collections.Counter(r['class_name'] for r in rs).most_common(1)[0][0]=='bus':continue
    for a,b in zip(rs,rs[1:]):
        f=int(a['source_frame'])+6
        if f+6==int(b['source_frame']) and a['lane']==b['lane']:
            gaps.append((f,i,(center(a)+center(b))/2))
gaps.sort()
cap=cv2.VideoCapture('artifacts/originals/Intersection_Merged.MP4')
frames={}
for f,i,p in gaps:
    cap.set(1,f-12)
    for j in range(f-12,f+13):
        if (j-f)%6:
            assert cap.grab()
            continue
        ok,img=cap.read()
        assert ok
        x,y=np.rint(p).astype(int)
        frames[f,j]=img[y-90:y+90,x-144:x+144].copy()
cap.release()
sheet=np.vstack([np.hstack([frames[f,j] for j in (f-6,f,f+6)]) for f,i,p in gaps])
cv2.imwrite(str(out/'raw.jpg'),sheet)
print([(f,i,(i,f) in seen) for f,i,p in gaps])
# Visual labels from the unannotated triplets, before applying the repair.
truth={10112:'pickup',10142:'pickup',10346:'red vehicle',10478:'silver car',10484:'pickup',10514:'red vehicle',10640:'white van',10766:'three-wheeler'}
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1152x456','-r','5','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'comparison.mp4')],stdin=subprocess.PIPE)
for f,i,p in gaps:
    nearby=[k for k,rs in rows.items() for r in rs if int(r['source_frame'])==f and np.linalg.norm(center(r)-p)<45]
    obs={int(r['source_frame']):center(r) for r in rows[i]}
    fill=(i,f) not in seen and not nearby and np.linalg.norm(obs[f-6]-obs[f+6])<50
    print(f,i,nearby,fill,truth[f])
    for j in range(f-6,f+7,6):
        panels=[]
        for side,title in enumerate(['Original','One-frame repair']):
            canvas=np.full((456,576,3),22,np.uint8)
            canvas[48:408]=cv2.resize(frames[f,j],(576,360))
            xy=obs.get(j)
            color=(248,234,55)
            status='Observed'
            if xy is None:
                status='No lane observation'
                color=(60,110,255)
                if side and fill:
                    xy=p
                    status='Interpolated'
                    color=(50,205,255)
                elif side:
                    status='Skipped: class change'
            if xy is not None:
                pt=tuple(np.rint((xy-np.rint(p))*2+[288,228]).astype(int))
                cv2.circle(canvas,pt,18,(20,20,20),6,16)
                cv2.circle(canvas,pt,18,color,3,16)
            cv2.putText(canvas,title+'   /   '+truth[f],(14,32),0,.79,(245,245,245),2,16)
            cv2.putText(canvas,f'#{i}   Frame {j}   {status}',(14,440),0,.69,color,2,16)
            panels.append(canvas)
        ff.stdin.write(np.hstack(panels).tobytes()*(6 if j==f else 3))
ff.stdin.close()
assert ff.wait()==0
