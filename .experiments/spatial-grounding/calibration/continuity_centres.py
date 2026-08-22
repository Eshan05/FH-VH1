"""Challenge small-foreground matching with the nearest real alternative body."""
from continuity_spaced import trial as prior, read, control, pd, np, cv2, gallery, clips, spaced
from continuity_long import patches, exclusive, analyze

trial = prior.parent/'centres'


def dates(z,side):
    return [(z.a if side=='left' else z.b,int(f)) for f in getattr(z,side).split()]


def match(c,split,q):
    t = control(c,'boxes') if split else read(c)
    t = t[~t.class_name.eq('motorcycle')]
    groups = dict(tuple(t.groupby('track_id')))
    by_time = dict(tuple(t.groupby('source_frame')))
    tasks = []
    for z in q.itertuples():
        left,right = dates(z,'left'),dates(z,'right')
        tasks.append((z,left,right))
        at = by_time[z.start]
        true = at[at.track_id.eq(z.b)].iloc[0]
        opts = at[~at.track_id.isin([z.a,z.b])]
        dist = np.hypot(opts.x-true.x,opts.y-true.y)
        for tag in opts.loc[dist.sort_values().index].track_id:
            alt = spaced(groups,tag,z.start,False,split)
            if len(alt)>=3:
                tasks.append((z._replace(kind='nearest',b=tag),left,alt))
                break
    samples = patches(c,t,tasks)
    data = []
    for z,a,b in tasks:
        x,y = [samples[k] for k in a],[samples[k] for k in b]
        votes,score = gallery(x,y,12)
        wide = z.spaced if z.kind!='nearest' else gallery(x,y)[0]
        data.append(dict(clip=c.name,a=z.a,b=z.b,kind=z.kind,end=z.end,start=z.start,
                         votes=votes,score=score,wide=wide))
    return pd.DataFrame(data)


def records(kind):
    q = pd.read_csv(prior/f'{kind}.csv')
    groups = []
    for name,g in q.groupby('clip'):
        target = trial/f'windows-{kind}-{name}.csv'
        if not target.exists():
            p = match(next(clips(int(name))),kind=='test',g)
            p.to_csv(target,index=False)
        else:
            p = pd.read_csv(target)
        print(kind,name,p.groupby('kind').votes.agg(['size',lambda k:(k>=3).sum()]).to_numpy().tolist(),flush=True)
        groups.append(p)
    counts = pd.concat(groups)
    counts.to_csv(trial/f'windows-{kind}.csv',index=False)
    actual = q.merge(counts[counts.kind.ne('nearest')],on=['clip','a','b','kind','end','start'],
                     validate='one_to_one')
    nearest = counts[counts.kind.eq('nearest')]
    print('Nearest vs original / compact',len(nearest),nearest.wide.ge(3).sum(),nearest.votes.ge(3).sum())
    print(actual[actual.kind.ne('same')][['kind','a','b','hits','spaced','votes','score']].round(2))
    actual['eligible'] |= actual.clear&actual.votes.ge(3)
    actual['selected'] = False
    if kind=='natural':
        for _,p in actual[actual.eligible].groupby('clip'):
            actual.loc[exclusive(p).index,'selected'] = True
    actual.to_csv(trial/f'{kind}.csv',index=False)
    return not nearest.votes.ge(3).any()


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    a,b = records('natural'),records('test')
    if a and b:
        analyze(trial)
    else:
        print('Do not adopt the compact gallery alone: nearest vehicle false matches')
