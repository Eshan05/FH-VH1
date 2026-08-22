import csv
import subprocess
from pathlib import Path
import cv2
from reference import picks, sets, offset
from extension import extra

root = Path(__file__).resolve().parent
dst = root / 'expanded'
dst.mkdir(exist_ok=True)
samples = [row for row in picks({**sets, **extra}) if row[0] != 5700]
with (dst / 'reference.csv').open('w', newline='') as file:
    out = csv.writer(file)
    out.writerow('split,source_frame,region,track_uid,class_name,x1,y1,x2,y2'.split(','))
    for start, frame, region, boxes in samples:
        for tag, name, box, lane in boxes:
            coords = [round(2*(v+offset(region)[i%2])) for i,v in enumerate(box)]
            out.writerow(['added' if start in extra else 'pilot', frame, region,
                          f'{start}:{tag}', name, *coords])

cap = cv2.VideoCapture(str(root.parents[2]/'artifacts/originals/Intersection_Merged.MP4'))
assert (cap.get(3), cap.get(4)) == (3840,2160)
cmd = ['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','960x720',
       '-r','2','-i','-','-r','24','-pix_fmt','yuv420p','-movflags','+faststart',str(dst/'reference.mp4')]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
    for start, frame, region, boxes in picks(extra):
        cap.set(1,frame)
        ok, raw = cap.read()
        assert ok
        x,y = (155,48) if region == 'R' else (190,0)
        img = raw[2*y:2*y+640,2400+2*x:2400+2*x+960].copy()
        img = cv2.copyMakeBorder(img,80,0,0,0,cv2.BORDER_CONSTANT,value=(26,24,21))
        cv2.putText(img,f'Reference   /   {region}   /   frame {frame}',(22,32),0,.8,(255,255,255),2)
        cv2.putText(img,'Sampled stills     C  car     M  motorcycle     T  tricycle     /     local IDs',(22,62),0,.56,(210,210,210),1,cv2.LINE_AA)
        for tag,name,box,_ in boxes:
            a,b,c,d = [round(2*(v-(x if i%2==0 else y-40))) for i,v in enumerate(box)]
            color = {'car':(145,255,140),'motorcycle':(255,230,95),'tricycle':(60,200,255)}[name]
            cv2.rectangle(img,(a,b),(c,d),color,2)
            k = d+19 if name=='tricycle' else b-6
            cv2.rectangle(img,(a,k-15),(a+29,k+3),color,-1)
            cv2.putText(img,name[0].upper()+str(tag),(a+2,k),0,.5,(0,0,0),1,cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
cap.release()
