"""Inter-frame inspection; no relinking and no edits to detector positions."""
from collections import defaultdict

from junction_paths import original
from junction_motion import flow_points,continue_flow,displacement
from junction_views import (cv2,np,pd,images,stabilization,dest,plane,box,save,
                            BG,titles,text,INK,LIGHT)

CW,CH,HEAD = 218,144,26
COLS = ['entry','early','middle','late','exit']


def windows(k, stride, visits):
    # Inspect centre of the four endpoint observations, and the nearest three
    # arclength quartiles. Every still falls between observations.
    samples = []
    for row,ev in enumerate(visits.itertuples()):
        g = k[k.piece.eq(ev.piece)&k.source_frame.between(ev.entry_frame-stride*3, ev.exit_frame+stride*3)]
        z = g[g.source_frame.between(ev.entry_frame,ev.exit_frame)]
        if g.source_frame.diff().dropna().ne(stride).any() or len(g)!=len(z)+6:
            raise ValueError('Missing four-point endpoint')
        d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(z[['x','y']].values,axis=0),axis=1))]
        ii = np.searchsorted(d,d[-1]*np.array([.25,.5,.75]))-1
        for col,j in enumerate([1,*(ii+3),len(g)-3]):
            part = g.iloc[j:j+2]
            pos = part[['x','y']].mean().values
            mid = int(part.source_frame.iloc[0]+stride//2)
            # The identity determines the crop only. No box, side or split is drawn.
            cx,cy = np.rint(pos).astype(int)
            samples.append([row,col,ev.track_id,ev.piece,mid,cx-CW//2,cy-CH//2])
        yield ev,g,samples[-5:]


def carry(start,buf,g,dt,rows):
    # Seed once at t; the next tracker position is used only for scoring.
    seeds,ends = [],[]
    for r in g.itertuples():
        x,y = r.x-box[0],r.y-box[1]
        w = 9 if r.class_name=='motorcycle' else 14
        seeds.append(flow_points(buf[0],x,y,w,w))
        ends.append(len(seeds[-1]))
    p = np.concatenate(seeds,axis=0)
    q = p.copy()
    valid = np.ones(len(p),bool)
    for a,b in zip(buf,buf[1:]):
        if not valid.any():
            break
        nxt,ok = continue_flow(a,b,q[valid])
        q[valid] = nxt
        valid[valid] = ok
    u = 0
    for r,n in zip(g.itertuples(),ends):
        pick = slice(u,u+n)
        dx,dy,hits = displacement(p[pick],q[pick],valid[pick])
        error = np.hypot(r.dx-dx,r.dy-dy)
        rows.append([r.track_id,r.piece,start,start+dt,r.phase,r.class_name,
                     r.x,r.y,r.dx,r.dy,dx,dy,hits,error])
        u += n


def review():
    k,stride,visits = original()
    flows,records,plan = [],[],[]
    sheets = defaultdict(lambda: np.full(((CH+HEAD)*6,5*CW,3),BG,'uint8'))
    labels = defaultdict(list)
    for e,g,samples in windows(k,stride,visits):
        plan.extend(samples)
        g = g.copy()
        g[['dx','dy']] = g[['x','y']].shift(-1).values-g[['x','y']].values
        g['phase'] = np.select([g.source_frame<e.entry_frame,g.source_frame>=e.exit_frame],
                               ['entry','exit'],'crossing')
        records.append(g.iloc[:-1])
    q = pd.concat(records,ignore_index=True)
    table = pd.DataFrame(plan,columns='row col track_id piece source_frame left top'.split())
    table.to_csv(dest/'inspection-frames.csv',index=False)
    intervals = {f:h for f,h in q.groupby('source_frame')}
    mat = stabilization()
    start,stop = q.source_frame.min(),q.source_frame.max()+stride
    buf = []
    for f,raw in images(range(start,stop+1)):
        im = plane(raw,mat[f])
        for r in table[table.source_frame.eq(f)].itertuples():
            a,b = r.left-box[0],r.top-box[1]
            page,slot = divmod(r.row,6)
            y,x = slot*(CH+HEAD),r.col*CW
            tile = im[b:b+CH,a:a+CW]
            sheets[page][y+HEAD:y+HEAD+CH,x:x+CW] = tile
            labels[page] += [text(x+6,y+12,f'{r.track_id}   {COLS[r.col]}',14,INK),
                             text(x+CW-8,y+12,str(f),13,LIGHT,'rm')]
        buf.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        if len(buf)==stride+1:
            if f-stride in intervals:
                carry(f-stride,buf,intervals[f-stride],stride,flows)
            buf = buf[-1:]
    for page,sheet in sheets.items():
        titles(sheet,labels[page])
        save(dest/f'evidence-{page+1}.jpg',sheet)
    data = pd.DataFrame(flows,columns=('track_id piece source_frame next_frame phase class_name x y '
                                       'dx dy flow_dx flow_dy points disagreement_px').split())
    if len(data)!=len(q):
        raise ValueError('Incomplete check')
    data.to_csv(dest/'motion-check.csv',index=False,float_format='%.5f')
    h = data.groupby('phase').disagreement_px
    print(h.agg(['size','count','median','max']))
    print('Review:',data[data.disagreement_px.gt(8)].groupby('track_id').size().to_dict())


if __name__=='__main__':
    cv2.setNumThreads(2)
    review()
