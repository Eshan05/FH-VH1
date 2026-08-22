"""Raw time-transfer contact sheets. Show the same locations without predicted labels."""
from collections import defaultdict
from junction_views import (np,cv2,save,images,plane,titles,text,BG,INK,LIGHT,box)
from junction_routes import new_lines,distance
from junction_transfer import alignment,extra,stress,returns

W,H = 218,144


def review(folder=extra):
    rows = list(new_lines(None if folder==extra else folder))
    groups = defaultdict(list)
    for i,z in enumerate(rows):
        d = distance(z.line)
        ids = np.abs(np.linspace(0,d[-1],5)[:,None]-d[None,:]).argmin(axis=1)
        for j,(u,v) in enumerate(z.line[ids]):
            f = int(z.path.source_frame.iloc[ids[j]])
            groups[f].append((i,j,round(u)-box[0],round(v)-box[1]))
    boards = {n:np.full((min(6,len(rows)-n*6)*(H+26),5*W,3),BG,'uint8')
              for n in range((len(rows)+5)//6)}
    mats = alignment(folder)
    labels = defaultdict(list)
    for f,raw in images(groups):
        im = plane(raw,mats[f])
        for i,j,x,y in groups[f]:
            n,a = divmod(i,6)
            top,left = a*(H+26),j*W
            boards[n][top+26:top+26+H,left:left+W] = im[y-H//2:y+H//2,x-W//2:x+W//2]
            labels[n].extend([text(left+6,top+12,f'{rows[i].clip}s    {rows[i].track}',14,INK),
                              text(left+W-8,top+12,str(f),13,LIGHT,'rm')])
    for n,im in boards.items():
        titles(im,labels[n])
        save(folder/f'traversals-{n+1}.jpg',im)
    print(folder,len(rows))


if __name__=='__main__':
    import sys
    cv2.setNumThreads(2)
    if '--returns' in sys.argv:
        review(returns)
    else:
        review()
        review(stress)
