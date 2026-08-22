from pathlib import Path
import json,cv2,numpy as np
project=Path(__file__).resolve().parents[3]
src=Path(__file__).resolve().parents[1]/'merge'
cases=[('Intersection120',range(31,40),2810,270,256,180),('Intersection330',range(9,18),2020,487,256,180),('Multi_Road120',range(13,22),1430,515,256,180),('Intersection330',range(9,18),3150,96,640,480)]
def frames(name):
    cap=cv2.VideoCapture(str(project/'artifacts/originals'/(name[:-3]+'_Merged.MP4')))
    start=json.loads((src/name/'01.json').read_text())['source']
    cap.set(1,start)
    for f,p in enumerate(sorted((src/name).glob('*.json')),1):
        assert json.loads(p.read_text())['source']==start+(f-1)*6
        ok,im=cap.read()
        assert ok
        yield f,im
        for _ in range(5):cap.grab()
    cap.release()
if __name__=='__main__':
    for name in sorted(set(c[0] for c in cases)):
        for f,im in frames(name):
            for j,(n,fs,x,y,w,h) in enumerate(cases):
                if name==n and f in fs:cv2.imwrite(f'{j}-{f}.png',im[y:y+h,x:x+w])
    for j,(_,fs,*_) in enumerate(cases):
        images=[cv2.resize(cv2.imread(f'{j}-{f}.png'),(256,180)) for f in fs]
        cv2.imwrite(f'{j}.jpg',np.vstack([np.hstack(images[i:i+3]) for i in range(0,9,3)]))
