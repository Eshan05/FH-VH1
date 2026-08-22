from pathlib import Path
import cv2,numpy as np,pandas as pd
rows=[]
for name in ['Multi_Road','Intersection','Fresh']:
    out=Path('gap')/name
    src=out if name=='Fresh' else Path('hold')/name
    offset=np.array([800,715] if name=='Multi_Road' else [700,385])
    d=pd.read_csv(src/'motion.csv')
    for p in pd.read_csv(out/'joins.csv').itertuples():
        a=d[d.id==p.before].iloc[-1]
        b=d[d.id==p.after].iloc[0]
        center=np.rint(offset+[(a.x+b.x)/2,(a.y+b.y)/2]).astype(int)
        row=[]
        print(name,p.before,p.after,int(a.frame/6),int(b.frame/6),center)
        for i in range(int(a.frame/6)-1,int(a.frame/6)+5):
            im=cv2.imread(str(src/f'{min(i,24)}.jpg'))
            patch=cv2.getRectSubPix(im,(140,100),tuple(map(float,center)))
            patch=cv2.resize(patch,(210,150))
            g=d[(d.frame==i*6)&d.id.isin([p.before,p.after])]
            for pt in g.itertuples():
                xy=np.rint((offset+[pt.x,pt.y]-center+[70,50])*1.5).astype(int)
                cv2.circle(patch,xy,17,(30,240,240),1,16)
            row.append(patch)
        rows.append(np.hstack(row))
cv2.imwrite('gap/joins.jpg',np.vstack(rows))
