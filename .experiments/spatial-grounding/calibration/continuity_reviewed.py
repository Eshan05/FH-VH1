"""One simultaneous position per supported co-moving footprint, never an average."""
from continuity_source import out,clips,pd,np,primary
from continuity_final import trial as measured,entries
from continuity_score import qualified,movements,report,control,check
from continuity_boxes import assign_pieces
from continuity_overlap import trial as inspection,PPM

trial = out/'reviewed'


def simultaneous(t,pairs):
    paths = dict(tuple(t.groupby('track_id')))
    events,decisions = [],[]
    for z in pairs.itertuples():
        if not (z.ca==z.cb and z.ca in ('bus','motorcycle') and
                z.valid>=.8*z.n and z.ios>=.35 and z.area>=.5):
            continue
        large = z.ca=='bus'
        if large:
            if z.worst>6*PPM or z.n<10:
                continue
        elif z.worst>PPM or not z.inside:
            continue
        a,b = paths[z.a],paths[z.b]
        g = a.merge(b,on='source_frame',validate='one_to_one')
        if len(g)!=z.n or len(g)<3:
            raise ValueError('Changed overlap')
        coords = g[['x_x','y_x','x_y','y_y']].to_numpy()
        u,v = np.split(coords[-1]-coords[0],2)
        lengths = np.linalg.norm(u),np.linalg.norm(v)
        if min(lengths)<(4 if large else .5)*PPM or u@v<.8*np.prod(lengths):
            continue
        # Keep an actual centre from the longer observation history. Neither
        # ID is suppressed when it is the only one visible. Their names stay
        # distinct, so alternate choices cannot draw false connecting lines.
        if len(a)==len(b):
            continue
        keep,skip = (z.a,z.b) if len(a)>len(b) else (z.b,z.a)
        decisions.append(dict(clip=z.clip,keep=keep,alternate=skip,kind=z.ca,
              shared=len(g),first=z.first,last=z.last,ios=z.ios,area=z.area,
              farthest=z.worst,cosine=(u@v)/np.prod(lengths)))
        for f in g.source_frame:
            events.append(dict(clip=z.clip,source_frame=f,keep=keep,alternate=skip))
    if not events:
        return t,[],[]
    d = pd.DataFrame(events)
    keys = ['source_frame','track_id']
    times = pd.concat([d[['source_frame',n]].rename(columns={n:'track_id'}) for n in ['keep','alternate']])
    if times.duplicated(keys).any():
        raise ValueError('Three competing labels need review')
    q = t.merge(d.rename(columns={'alternate':'track_id'}),on=['clip',*keys],how='left',validate='one_to_one')
    left = q[q.keep.isna()].drop(columns='keep')
    collisions = q[q.keep.notna()].copy()
    if len(collisions)!=len(events):
        raise ValueError('Lost footprint witness')
    collisions['keep'] = collisions.keep.astype(int)
    return assign_pieces(left),decisions,collisions.to_dict('records')


def run():
    trial.mkdir(exist_ok=True)
    pairs = pd.read_csv(inspection/'pairs.csv')
    before,after,labels,summary,points,old = [],[],[],[],[],[]
    for c in clips():
        t = pd.read_csv(measured/f'input-{c.name}.csv')
        v,d,r = simultaneous(t,pairs[pairs['clip']==c.name])
        summary.extend(d)
        points.extend(r)
        v.to_csv(trial/f'input-{c.name}.csv',index=False)
        labels.extend(check(c,v,'reviewed'))
        before.extend(qualified(c,t))
        old.extend(qualified(c,control(c,'original')))
        moves = qualified(c,v)
        after.extend(moves)
        if c.name==primary:
            e = entries(c,v,moves)
            pd.testing.assert_frame_equal(e,pd.read_csv(measured/'entries.csv').fillna({'strict_exit':''}),
                                      check_dtype=False,atol=1.e-6,rtol=0)
            e.to_csv(trial/'entries.csv',index=False)
    pd.DataFrame(summary).to_csv(trial/'footprints.csv',index=False)
    pd.DataFrame(points).to_csv(trial/'alternates.csv',index=False)
    print(pd.DataFrame(summary).groupby(['clip','kind']).shared.agg(['size','sum']))
    report(labels,trial)
    movements(before,after,trial)
    u = pd.read_csv(trial/'comparisons.csv')
    if not u.status.eq('same').all() or len(u)!=len(before):
        raise ValueError('Review changed a movement')
    final = trial/'against-original'
    final.mkdir(exist_ok=True)
    movements(old,after,final)
    items = [dict(clip=z.clip,track_id=z.track,piece=z.piece,origin=z.origin,
                  destination=z.destination,first=z.path.source_frame.iloc[0],
                  last=z.path.source_frame.iloc[-1],samples=len(z.path),
                  from_boxes=z.path.source.eq('detector').sum()) for z in after]
    pd.DataFrame(items).to_csv(trial/'movements.csv',index=False)


if __name__=='__main__':
    run()
