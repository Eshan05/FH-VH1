from pathlib import Path
import cv2,json
root=Path(__file__).resolve().parent
cases=[
    ('trtIntersection120','bike',2935,360,184,[31,33,34,35,36,37,39]),
    ('trtMulti_Road120','cars',2034,574,124,[20,23,24,25]),
    ('Intersection330-full','bus',3500,320,540,[4,7,9,12,19,22]),
    ('Intersection330-full','car',2148,577,250,[9,11,12,13,14,15,17]),
    ('trtMulti_Road120','van',631,638,128,[16,18,19,20,22,24])]
output={}
for name,label,x,y,w,ids in cases:
    frames=json.loads((root/(name+'.json')).read_text())
    video='Multi_Road' if 'Multi' in name else 'Intersection'
    cap=cv2.VideoCapture(f'artifacts/originals/{video}_Merged.MP4')
    output[label]=[]
    start=next(iter(frames[str(ids[0])].values()))['s']
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    for f in ids:
        rows=list(frames[str(f)].values())
        target=rows[0]['s']
        while start<target:
            assert cap.grab()
            start+=1
        ok,img=cap.read()
        assert ok
        start+=1
        h=w*3//4
        l=x-w//2;t=y-h//2
        file=f'{label}{f}.png'
        assert cv2.imwrite(str(root/file),img[t:t+h,l:l+w])
        boxes=[]
        for r in rows:
            a,b,c,d=r['b']
            if l<(a+c)/2<l+w and t<(b+d)/2<t+h:
                boxes.append([r['i'],r['c'],a-l,b-t,c-a,d-b])
        output[label].append(dict(file=file,t=rows[0]['t'],boxes=boxes,w=w,h=h))
    cap.release()
(root/'cases.json').write_text(json.dumps(output))
