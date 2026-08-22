from windows import *
import subprocess
# Manual target centers on unannotated 270x180 contact sheets, every 3rd observation.
refs=[
('Pedestrian',20,25,[(159,59),(155,60),(152,60),(152,60),(150,60),(148,59),(146,58),(145,58),(143,58)]),
('Yellow motorcycle',29,29,[(48,134),(75,117),(99,98),(112,88),(114,87),(114,87),(114,86),(114,86),(114,86)]),
('Bus',92,66,[(146,76),(137,81),(129,87),(120,92),(110,97),(104,101),(100,104),(96,107),(89,111)]),
('Tanker',36,14,[(231,81),(212,82),(196,83),(176,84),(157,85),(140,86),(121,88),(103,90),(80,92)])]
methods=['fasttrack','botsort','ocsort','deepocsort','strong++']
titles=['FastTrack','BoT-SORT','OC-SORT','Deep OC-SORT','StrongSORT++']
def txt(a,s,x,y,color=(245,245,245)):
    cv2.putText(a,s,(x,y),0,.76,color,2,16)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1620x896','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','windows.mp4'],stdin=subprocess.PIPE)
report=[]
for j,(name,start,x,y,w,h) in enumerate(spec):
    data=json.loads(Path('aligned',name+'.json').read_text())
    desc,bw,bh,anchors=refs[j]
    matches={k:[] for k in methods}
    for t in range(25):
        f=start+t
        cx,cy=[np.interp(t,range(0,25,3),v) for v in zip(*anchors)]
        g=np.array([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2])*2
        crop=cv2.imread(f'sample{j}_{t}.png')
        panels=[]
        for k,title in zip(['ref']+methods,[desc]+titles):
            a=np.full((448,540,3),23,np.uint8)
            a[44:404]=crop
            txt(a,title,12,30)
            txt(a,f'{int(name[-3:])+(f-1)*.2002:.1f} s',415,30)
            if k=='ref':
                boxes=[(1,0,g)]
                detail=name[:-3].replace('_',' ')+'   /   Target'
            else:
                boxes=[]
                for fr,i,c,*box in data[k]:
                    if fr!=f:continue
                    b=(np.array(box)-[x,y,x,y])*540/w
                    inter=np.maximum(0,np.minimum(b[2:],g[2:])-np.maximum(b[:2],g[:2])).prod()
                    iou=inter/(np.prod(b[2:]-b[:2])+4*bw*bh-inter)
                    if iou>=.5:boxes.append((iou,i,b))
                boxes.sort(key=lambda b:-b[0])
                matches[k].append([i for _,i,_ in boxes])
                detail='    '.join(f'ID {i}' for _,i,_ in boxes) or 'No match at IoU 0.50'
            color=(255,255,255) if k=='ref' else (225,240,70) if len(boxes)==1 else (55,155,255)
            for _,_,box in boxes:
                b=np.rint(box).astype(int)
                cv2.rectangle(a[44:404],tuple(b[:2]),tuple(b[2:]),color,3)
            txt(a,detail,12,434,color)
            panels.append(a)
        ff.stdin.write(np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]).tobytes())
    report.append(matches)
    for k,L in matches.items():
        print(j,k,sum(bool(a) for a in L),sum(len(a)>1 for a in L),sorted({i for a in L for i in a}))
ff.stdin.close()
assert ff.wait()==0
Path('windows.json').write_text(json.dumps(report))
