"""Measure missing left-entry observations, never draw inferred positions."""
import sys
from collections import defaultdict

from continuity_source import clips, stride, out, pd, np, cv2, window, S, T
from approach_views import register, transform
from east_extent import outer
from junction_motion import flow_points, continue_flow, displacement
from junction_holes import detect, family, LIMIT

source = out/'guarded'
trial = out/'gaps'
MAX = 5


def read(c):
    return pd.read_csv(source/f'input-{c.name}.csv')


def events(t):
    x = pd.DataFrame(outer(t))
    entrants = t[t.track_id.isin(x[x.upstream.notna()].track_id)]
    spans = entrants.groupby('piece').size()
    n = 0
    for idx,g in entrants.groupby('track_id'):
        for i in np.flatnonzero(g.source_frame.diff().between(2*stride,(MAX+1)*stride)):
            yield 'gap',g.iloc[i-1],g.iloc[i]
        largest = spans.loc[g.piece.unique()].idxmax()
        p = g[g.piece==largest]
        length = (n%MAX)+1
        if len(p)>=length+10:
            i = (len(p)-length)//2
            yield 'hidden',p.iloc[i-1],p.iloc[i+length]
            n += 1


def cases():
    rows = []
    n = 0
    for c in clips():
        t = read(c)
        by_frame = dict(tuple(t.groupby('source_frame')))
        for sample,p,q in events(t):
            possible = by_frame[q.source_frame]
            small = p.class_name=='motorcycle'
            others = possible[possible.track_id.ne(q.track_id) &
                              possible.class_name.eq('motorcycle').eq(small)]
            variants = [('actual',q)]
            if len(others):
                d = np.hypot(others.x-q.x,others.y-q.y)
                variants.append(('swapped',others.loc[d.idxmin()]))
            for name,v in variants:
                rows.append(dict(clip=c.name,case=n,sample=sample,trial=name,track_id=p.track_id,
                          first=p.source_frame,last=q.source_frame,vehicle=family(p.class_name),
                          missing=(q.source_frame-p.source_frame)//stride-1,
                          x0=p.x,y0=p.y,x1=v.x,y1=v.y,next_id=v.track_id))
            n += 1
    table = pd.DataFrame(rows)
    print(table.groupby(['sample','trial']).missing.agg(['size','sum']),flush=True)
    return table


def follow(frames,x,y,small):
    r = 9 if small else 14
    start = flow_points(frames[0],x,y,r,r)
    active = start.copy()
    mask = np.ones(len(start),bool)
    for i,(a,b) in enumerate(zip(frames,frames[1:]),1):
        if mask.any():
            active[mask],valid = continue_flow(a,b,active[mask])
            mask[mask] = valid
        if i%stride==0:
            dx,dy,count = displacement(start,active,mask)
            yield dx,dy,count


def optical(todo,folder=trial):
    # Crop each endpoint separately. A wrong successor cannot move the
    # before-camera or expose the hidden centre to either direction.
    active = defaultdict(list)
    for i,q in todo.iterrows():
        for f in range(int(q['first']),int(q['last'])+1):
            active[f].append(i)
    fixed = {f:c.matrix(f) for c in clips() for f in c.frames}
    history,records,registered = {},[],[]
    for f,raw,mat,n,err in register(active):
        registered.append((f,n,err))
        grey = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
        matrix = fixed.get(f,S@T@mat)
        for i in active[f]:
            q = todo.loc[i]
            r = min(320,int(60+32*(1+q.missing)))
            for side,x,y in [('a',q.x0,q.y0),('b',q.x1,q.y1)]:
                # Share the forward flow images of the real and swapped tests.
                key = (q['case'],side,x,y)
                if key not in history:
                    history[key] = {}
                seq = history[key]
                if f not in seq:
                    seq[f] = cv2.warpPerspective(grey,window(x-r,y-r)@matrix,(2*r+1,2*r+1))
            if f!=q['last']:
                continue
            left = history[(q['case'],'a',q.x0,q.y0)]
            right = history[(q['case'],'b',q.x1,q.y1)]
            small = q.vehicle=='motorcycle'
            a = list(follow(list(left.values())[:-1],r,r,small))
            b = list(follow(list(right.values())[:0:-1],r,r,small))
            if len(a)!=q.missing or len(b)!=q.missing:
                raise ValueError('Unexpected source clock')
            for j,((dx,dy,u),(ex,ey,v)) in enumerate(zip(a,reversed(b),strict=True),1):
                records.append((q['case'],q.trial,q['first']+j*stride,
                                q.x0+dx,q.y0+dy,u,q.x1+ex,q.y1+ey,v))
        done = {todo.at[i,'case'] for i in active[f] if f==todo.at[i,'last']}
        history = {key:a for key,a in history.items() if key[0] not in done}
        if len(registered)%250==0:
            print('Raw frames',len(registered),'of',len(active),flush=True)
    pd.DataFrame(registered,columns=['source_frame','inliers','residual']).to_csv(folder/'clock.csv',index=False)
    pd.DataFrame(records,columns='case trial source_frame ax ay na bx by nb'.split()).to_csv(
         folder/'carry.csv',index=False)


def proposals(todo,folder=trial):
    rows = []
    names = ['person','bicycle','car','motorcycle','bus','truck','van','tricycle']
    for c in clips():
        for q in todo[todo['clip'].eq(c.name)&todo.trial.eq('actual')].itertuples():
            for f in range(q.first+stride,q.last,stride):
                a = c.boxes(f)
                xy = transform(c.matrix(f),(a[:,:2]+a[:,2:4])/2)
                for i,(z,p) in enumerate(zip(a,xy,strict=True)):
                    if int(z[5])<2:
                        continue
                    rows.append([q.case,f,0,i,*p,names[int(z[5])],z[4]])
    pd.DataFrame(rows,columns='case source_frame size index x y name score'.split()).to_csv(
        folder/'cached.csv',index=False)


def resolve(q,options,at,limit=LIMIT):
    data = dict(x=np.nan,y=np.nan,score=np.nan,near=np.nan,error=np.nan,how='',kind='',
                detected=-1,delta=np.hypot(q.ax-q.bx,q.ay-q.by))
    if min(q.na,q.nb)<4:
        return 'missing flow',data
    if data['delta']>limit:
        return 'motion disagreement',data
    p = options[options.name.map(family).eq(q.vehicle)]
    v = p[(np.hypot(p.x-q.ax,p.y-q.ay)<=limit)&(np.hypot(p.x-q.bx,p.y-q.by)<=limit)]
    if v.empty:
        return 'no detector',data
    pick = v.loc[v.score.idxmax()]
    other = at[at.track_id.ne(q.track_id)]
    near = np.hypot(other.x-pick.x,other.y-pick.y).min() if len(other) else np.inf
    data.update(x=pick.x,y=pick.y,score=pick.score,near=near,kind=pick['name'],
                detected=int(pick['index']),how='cache' if pick['size']==0 else str(int(pick['size'])))
    if q.sample=='hidden':
        truth = at[at.track_id.eq(q.track_id)].iloc[0]
        data['error'] = np.hypot(pick.x-truth.x,pick.y-truth.y)
    if near<=2*limit:
        return 'near another ID',data
    if (np.hypot(v.x-pick.x,v.y-pick.y)>limit).any():
        return 'conflict',data
    if pick.score<.35:
        return 'weak',data
    return 'measured',data


def score(todo,extra=False,folder=trial,limit=LIMIT,tracks=read):
    by_frame = {f:g for c in clips() for f,g in tracks(c).groupby('source_frame')}
    raw = pd.read_csv(folder/'cached.csv')
    if extra:
        raw = pd.concat([raw,pd.read_csv(folder/'proposals.csv')],ignore_index=True)
    crops = dict(tuple(raw.groupby(['case','source_frame'])))
    carry = pd.read_csv(folder/'carry.csv').merge(todo,on=['case','trial'],validate='many_to_one')
    rows = []
    for q in carry.itertuples():
        p = crops.get((q.case,q.source_frame),raw.iloc[:0])
        state,data = resolve(q,p,by_frame[q.source_frame],limit)
        rows.append(dict(case=q.case,trial=q.trial,source_frame=q.source_frame,state=state,**data))
    a = pd.DataFrame(rows).merge(carry,on=['case','trial','source_frame'],validate='one_to_one')
    # Two new points may not compete for one position. Artificial gaps are
    # separate tests and never compete with real ones or with each other.
    cand = a[a['sample'].eq('gap') & a.trial.eq('actual') & a.state.eq('measured')]
    for _,g in cand.groupby('source_frame'):
        if len(g)>1:
            d = g[['x','y']].to_numpy()
            conflict = (np.linalg.norm(d[:,None]-d[None,:],axis=2)<=2*limit).sum(1)>1
            a.loc[g.index[conflict],'state'] = 'collision'
    a['pass'] = a.state.eq('measured')
    a['whole'] = a.groupby(['case','trial'])['pass'].transform('all')
    name = 'retile' if extra else 'cache'
    if limit!=LIMIT:
        name += f'-{limit}'
    a.to_csv(folder/f'{name}-decisions.csv',index=False)
    print(pd.crosstab(a.state,[a['sample'],a.trial]))
    print('Complete gaps',a.drop_duplicates(['case','trial']).groupby(['sample','trial']).whole.sum())
    print('Displacement',a[a['pass']].groupby(['sample','trial']).error.agg(['count','median','max']))
    print(a[a['pass']&a.trial.eq('swapped')][['clip','track_id','next_id','source_frame','error','near']].head(12))
    return a


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    f = trial/'cases.csv'
    if not f.exists():
        cases().to_csv(f,index=False)
    todo = pd.read_csv(f)
    if 'flow' in sys.argv:
        if not (trial/'cached.csv').exists():
            proposals(todo)
        if not (trial/'carry.csv').exists():
            optical(todo)
        score(todo)
    if 'retile' in sys.argv:
        if not (trial/'proposals.csv').exists():
            detect(trial,matrices={f:mat for c in clips() for f,mat in c.mats.items()})
        score(todo,True)
