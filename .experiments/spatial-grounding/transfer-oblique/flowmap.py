from arms import *
from collections import defaultdict
a=cv2.imread(str(out/'overview.jpg'))//2
tr=defaultdict(list)
for l in (out/'junction_full.jsonl').read_text().splitlines():
    if not l.endswith(']'):continue
    f,rows=json.loads(l)
    for i,kind,x,y in rows:tr[i].append((int(x),int(y)))
for k,p in arms.items():cv2.polylines(a,[np.int32(p)],True,(255,255,255),1)
for v in tr.values():
    if np.linalg.norm(np.subtract(v[-1],v[0]))<65:continue
    for i in range(0,len(v)-2,3):
        color=(0,255,255) if v[i+2][0]>v[i][0] else (255,180,0)
        cv2.arrowedLine(a,v[i],v[i+2],color,1,16,tipLength=.25)
cv2.imwrite(str(out/'flowmap.jpg'),a)
