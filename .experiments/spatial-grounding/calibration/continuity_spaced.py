"""Sample at distinct positions rather than collecting many views of a queue."""
from continuity_long import trial as basic, read, np, pd, cv2, clips, stride, gallery
from continuity_long import PPM, GALLERY, exclusive, patches, control, analyze

trial = basic.parent/'spaced'


def spaced(points,tag,f,before,split):
    t = points[tag]
    r = t[(t.source_frame-f).abs()<=40*stride]
    if before:
        r = r[r.source_frame.le(f)].iloc[::-1]
        if split:
            r = r[r.source_frame.ne(f-stride)]
    else:
        r = r[r.source_frame.ge(f)]
    if split:
        # Never carry evidence through another source piece in a hidden test.
        r = r[r.piece.eq(r.piece.iloc[0])]
    keys = []
    last = None
    for z in r.itertuples():
        xy = np.array([z.x,z.y])
        if last is None or np.linalg.norm(xy-last)>=PPM:
            keys.append((tag,z.source_frame))
            last = xy
        if len(keys)==GALLERY:
            break
    if not keys or keys[0][1]!=f:
        raise ValueError('Missing first sample')
    return keys


def run(kind):
    table = pd.read_csv(basic/f'{kind}.csv')
    split = kind=='test'
    rows = []
    for number,part in table.groupby('clip'):
        c = next(clips(int(number)))
        dest = trial/f'{kind}-{number}.csv'
        if dest.exists():
            rows.append(pd.read_csv(dest))
            continue
        t = control(c,'boxes') if split else read(c)
        groups = dict(tuple(t.groupby('track_id')))
        todo = [(r,spaced(groups,r.a,r.end,True,split),spaced(groups,r.b,r.start,False,split))
                for r in part.itertuples()]
        samples = patches(c,t,todo)
        results = []
        for z,left,right in todo:
            if max(f for _,f in left)!=z.end or min(f for _,f in right)!=z.start:
                raise ValueError('Gap exposed')
            n,peak = gallery([samples[k] for k in left],[samples[k] for k in right])
            results.append(dict(clip=number,a=z.a,b=z.b,end=z.end,start=z.start,
                     spaced=n,best=peak,left=' '.join(str(f) for _,f in left),
                     right=' '.join(str(f) for _,f in right)))
        del samples
        v = pd.DataFrame(results)
        v.to_csv(dest,index=False)
        print(kind,number,len(v),flush=True)
        rows.append(v)
    q = table.merge(pd.concat(rows),on=['clip','a','b','end','start'],validate='one_to_one')
    q['improved'] = q.spaced.ge(3)&~q.hits.ge(3)
    q['eligible'] = q.clear&(q.hits.ge(3)|q.spaced.ge(3))
    q['selected'] = False
    if not split:
        for _,p in q[q.eligible].groupby('clip'):
            q.loc[exclusive(p).index,'selected'] = True
    q.to_csv(trial/f'{kind}.csv',index=False)
    print(q.groupby('kind').agg(n=('a','size'),eligible=('eligible','sum'),improved=('improved','sum')))
    print(q[~q.kind.eq('same')][['a','b','kind','hits','spaced','peak','best','clear']].round(2))


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    run('natural')
    run('test')
    analyze(trial)
