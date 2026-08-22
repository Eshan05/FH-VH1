"""Find traffic-backed controls when the fixed midpoints have no such neighbours."""
from continuity_neighbours import trial, order_witnesses, check
from continuity_long import side, compatible, gallery, patches
from continuity_spaced import spaced
from continuity_source import clips, pd, np, cv2, out
from continuity_score import control
from continuity_gaps import read
from continuity_links import PPM, exclusive


def find(t,exclude):
    groups = dict(tuple(t.groupby('track_id')))
    at = {f:(g.track_id.values,g[['x','y']].values,g.piece.values) for f,g in t.groupby('source_frame')}
    def nearby(tags,xy,p):
        d = np.linalg.norm(xy-p,axis=1)
        return tags[d.argsort()]
    for _,g in t.groupby('piece'):
        tag = g.track_id.iat[0]
        if tag in exclude or len(g)<21:
            continue
        frames = g.source_frame.to_numpy()
        xy = g[['x','y']].values
        for n in [6,9,12,15,16]:
            for i in range(7,len(g)-n-7):
                j = i+n+1
                if np.linalg.norm(xy[j]-xy[i])<2*PPM:
                    continue
                end,start = frames[i],frames[j]
                times = [at[end],at[start]]
                # Need neighbours on both sides before doing the full test;
                # a discarded rival must never expose the hidden position.
                if None in order_witnesses(times,xy[i],xy[j],[tag]):
                    continue
                before = np.r_[i-7:i-1,i]
                p = side(tag,frames[before],xy[before],True)
                q = side(tag,frames[j:j+7],xy[j:j+7],False)
                if p is None or q is None or compatible(p,q) is None:
                    continue
                clear = True
                for k in range(i+1,j):
                    ids,pts,_ = at[frames[k]]
                    pos = xy[i]+(xy[j]-xy[i])*((k-i)/(j-i))
                    if np.any(np.linalg.norm(pts[ids!=tag]-pos,axis=1)<=1.5*PPM):
                        clear = False
                        break
                if not clear:
                    continue
                ids,pts,_ = at[start]
                for other in nearby(ids,pts,xy[j]):
                    if other==tag:
                        continue
                    alt = spaced(groups,other,start,False,True)
                    if len(alt)>=3:
                        break
                else:
                    continue
                if None in order_witnesses(times,xy[i],xy[j],[tag,other]):
                    continue
                left = spaced(groups,tag,end,True,True)
                right = spaced(groups,tag,start,False,True)
                event = dict(a=tag,end=end,start=start)
                yield dict(event,b=tag,kind='same'),left,right
                yield dict(event,b=other,kind='nearest'),left,alt
                break


def run():
    cv2.setNumThreads(2)
    nat = pd.read_csv(out/'centres'/'natural.csv')
    rows = []
    for c in clips():
        avoid = nat[nat['clip']==c.name]
        t = read(c) if len(avoid) else control(c,'boxes')
        t = t[t.class_name.ne('motorcycle')]
        todo = list(find(t,set(avoid.a)|set(avoid.b)))
        print(c.name,len(todo)//2,'bracketed controls',flush=True)
        if not todo:
            continue
        sample = patches(c,t,todo)
        records = []
        for z,left,right in todo:
            a,b = [sample[k] for k in left],[sample[k] for k in right]
            votes,score = gallery(a,b,12)
            records.append(dict(z,clip=c.name,votes=votes,wide=gallery(a,b)[0],score=score))
        del sample
        q = pd.DataFrame(records)
        rows.extend(check(c,'natural' if len(avoid) else 'test',q))
    if not rows:
        print('No controls. Not released.')
        return
    tests = pd.DataFrame(rows)
    tests.to_csv(trial/'pack-check.csv',index=False)
    print(tests.groupby(['clip','kind']).agg(n=('a','size'),ids=('a','nunique'),
         visual=('visual','sum'),pass_all=('corroborated','sum')))
    print(tests[tests.corroborated].groupby(['clip','kind']).a.unique().to_string())
    prior = pd.read_csv(trial/'tests.csv')
    all_tests = pd.concat([prior,tests],ignore_index=True)
    if (all_tests.loc[all_tests.kind.isin(['rival','swap']),'corroborated'].any() or
            not tests.loc[tests.kind.eq('same'),'corroborated'].any()):
        print('Insufficient support, not released.')
        return
    keys = ['clip','a','b','end','start']
    links = prior[prior.kind.eq('natural')].merge(nat[keys+['clear']],on=keys,validate='one_to_one')
    links['selected'] = False
    for _,g in links[links.clear&links.corroborated].groupby('clip'):
        links.loc[exclusive(g).index,'selected'] = True
    links.to_csv(trial/'supplement.csv',index=False)


if __name__=='__main__':
    run()
