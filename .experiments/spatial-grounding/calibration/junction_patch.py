"""Compare raw and background-relative patch checks; inspect failed optical intervals."""
from junction_views import (images,plane,stabilization,np,pd,cv2,dest,box,BG,titles,text,
                            save,INK,PPM)


def peak(a,b,x,y,w,radius=3*PPM):
    left,top = x-w-radius,y-w-radius
    if left<0 or top<0 or x+w+radius>=a.shape[1] or y+w+radius>=a.shape[0]:
        return None
    patch = a[y-w:y+w+1,x-w:x+w+1]
    search = b[top:y+w+radius+1,left:x+w+radius+1]
    scores = cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
    _,val,_,(u,v) = cv2.minMaxLoc(scores)
    scores[max(v-4,0):v+5,max(u-4,0):u+5] = -1
    if val<.8 or val-scores.max()<.06:
        return None
    return x+u-radius, y+v-radius


def match(a,b,x,y,w):
    f = peak(a,b,x,y,w)
    r = peak(b,a,*f,w) if f is not None else None
    if r is None or np.hypot(x-r[0],y-r[1])>1:
        return np.nan,np.nan
    return f[0]-x,f[1]-y


def check():
    table = pd.read_csv(dest/'motion-check.csv')
    failed = table[~table.disagreement_px.le(8)]
    matrix = stabilization()
    support = cv2.imread(str(dest/'surface.png'),0).astype('float32')
    stamps = set(table.source_frame)|set(table.next_frame)
    seq = {f:g for f,g in table.groupby('next_frame')}
    step, = (table.next_frame-table.source_frame).unique()
    rows = []
    w,h = 172,110
    page = np.full((h*((len(failed)+1)//2),w*6,3),BG,np.uint8)
    idx = {i:j for j,i in enumerate(failed.index)}
    labels = []
    middle = dict()
    for f,raw in images(stamps|set(failed.source_frame+step//2)):
        im = plane(raw,matrix[f])
        if f not in stamps:
            middle[f] = im
            continue
        now = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        diff = now.astype('float32')-support
        if f in seq:
            for r in seq[f].itertuples():
                if r.source_frame!=prev:
                    raise ValueError('Discontinuous pair')
                x,y = round(r.x)-box[0],round(r.y)-box[1]
                half = round(PPM*(.75 if r.class_name=='motorcycle' else 1.25))
                data = [r.Index]
                for a,b in [(gray,now),(adv,diff)]:
                    dx,dy = match(a,b,x,y,half)
                    data.extend([dx,dy,np.hypot(dx-r.dx,dy-r.dy)])
                rows.append(data)
                if r.Index not in idx:
                    continue
                i,j = divmod(idx[r.Index],2)
                e = r.disagreement_px
                err = f'{e:.1f} px' if np.isfinite(e) else 'no flow'
                labels.append(text(j*w*3+8,i*h+12,f'{r.track_id}    {prev} / {prev+step//2} / {f}    {err}',15,INK))
                for m,t in enumerate([last,middle[f-step//2],im]):
                    top,left = i*h+24,j*w*3+w*m
                    page[top:top+84,left:left+w-2] = t[y-42:y+42,x-w//2:x+w//2-2]
        prev,gray,adv,last = f,now,diff,im
    titles(page,labels)
    save(dest/'intervals.jpg',page)
    matches = pd.DataFrame(rows,columns='row raw_dx raw_dy raw_px fg_dx fg_dy fg_px'.split())
    result = table.join(matches.set_index('row'))
    result.to_csv(dest/'patch-check.csv',index=False,float_format='%.5f')
    for key in ['disagreement_px','raw_px','fg_px']:
        p = result[key]
        print(key,len(p),p.notna().sum(),p.median(),p.gt(8).sum(),p.max())
    print(result.loc[failed.index,['track_id','source_frame','disagreement_px','raw_px','fg_px']].round(1).to_string(index=False))


if __name__=='__main__':
    cv2.setNumThreads(2)
    check()
