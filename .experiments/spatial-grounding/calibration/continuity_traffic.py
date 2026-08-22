"""Second evidence layer. Link identities without ever plotting elapsed time as a line."""
from continuity_source import clips, pd, np, out, primary, stride
from continuity_reobserve import trial as source, read
from continuity_neighbours import trial as packed
from continuity_departure import trial as stopped
from continuity_final import entries
from continuity_long import relabel
from continuity_score import control, check, report, qualified, movements
from continuity_cases import crosswalk

trial = out/'traffic'


def evidence():
    moving = pd.read_csv(packed/'supplement.csv')
    waits = pd.read_csv(stopped/'decisions.csv')
    cols = ['clip','a','b','end','start','reason']
    links = pd.concat([moving[moving.selected].assign(reason='traffic order')[cols],
           waits[waits.selected & waits.kind.eq('restart')].assign(reason='stopped restart')[cols]],
           ignore_index=True)
    if any(links.duplicated(['clip',col]).any() for col in ['a','b']):
        raise ValueError('Competing associations')
    additions = []
    boxes = pd.read_csv(source/'retile-12-decisions.csv')
    if (boxes['pass'] & boxes.trial.eq('swapped')).any():
        raise ValueError('Detector check accepted a substitute')
    true = boxes[boxes['sample'].eq('gap') & boxes.trial.eq('actual') & boxes['pass']]
    for z in true.itertuples():
        link = links[(links['clip']==z.clip)&links.a.eq(z.track_id)&links.b.eq(z.next_id)]
        if len(link)!=1 or not link.end.item()<z.source_frame<link.start.item():
            raise ValueError('New position has no verified restart')
        additions.append(dict(clip=z.clip,track_id=z.track_id,source_frame=z.source_frame,source='detector',
             stage='reobserve',case=z.case,x=z.x,y=z.y,detector_class=z.kind,crop=z.how,
             box=z.detected,confidence=z.score,source_delta=z.delta))
    positions = pd.read_csv(stopped/'samples.csv')
    for z in waits[waits.selected & waits.kind.isin(['tail','internal'])].itertuples():
        q = positions[(positions['clip']==z.clip)&positions.test.eq(z.test)&positions.box.notna()]
        if q.source_frame.tolist()!=list(range(z.end+stride,z.start+int(z.kind=='tail'),stride)):
            raise ValueError('Partial detection series')
        for r in q.itertuples():
            additions.append(dict(clip=z.clip,track_id=z.a,source_frame=r.source_frame,source='detector',
                stage='series',case=z.test,x=r.x,y=r.y,detector_class=r.name,crop='cache',
                box=int(r.box),confidence=r.confidence,source_delta=r.delta))
    return links,pd.DataFrame(additions)


def combine(t,links,points):
    by_key = t.set_index(['track_id','source_frame'])
    for j in links.itertuples():
        earlier = t.loc[t.track_id.eq(j.a),'source_frame']
        later = t.loc[t.track_id.eq(j.b),'source_frame']
        if earlier.max()!=j.end or later.min()!=j.start or j.end>=j.start:
            raise ValueError('Overlapping or changed endpoints')
    extra = []
    for row in points.to_dict('records'):
        tag = row['track_id']
        basis = t[t.track_id.eq(tag)&t.source_frame.lt(row['source_frame'])].iloc[-1]
        if (tag,row['source_frame']) in by_key.index:
            raise ValueError('Already observed')
        extra.append(dict(row,class_name=basis.class_name,observed_id=np.nan,
                          original_piece=np.nan,piece=-1))  # relabel recomputes all pieces
    if extra:
        t = pd.concat([t,pd.DataFrame(extra)[t.columns]],ignore_index=True)
        for r in extra:
            near = t[t.source_frame.eq(r['source_frame']) & t.track_id.ne(r['track_id'])]
            if np.hypot(near.x-r['x'],near.y-r['y']).le(24).any():
                raise ValueError('Duplicate or conflicting detector centre')
    return relabel(t,links)


def run(trial=trial,additional=None):
    if (trial/'entries.csv').exists():
        raise FileExistsError(trial)
    trial.mkdir(exist_ok=True)
    links,points = evidence()
    if additional is not None:
        points = pd.concat([points,additional],ignore_index=True)
    print(links.to_string(index=False),flush=True)
    print(points.groupby(['stage','track_id','crop']).size())
    old,before,after,labels,tracks = [],[],[],[],{}
    for c in clips():
        t = read(c)
        original = control(c,'original')
        q = combine(t,links[links['clip']==c.name],points[points['clip']==c.name])
        # Normalise source crop sizes that travelled through numeric-only CSVs.
        q['crop'] = q.crop.astype('string').str.replace(r'\.0$','',regex=True)
        tracks[c.name] = q
        labels.extend(check(c,q,trial.name))
        old.extend(qualified(c,original))
        prior = t if additional is None else pd.read_csv(out/'traffic'/f'input-{c.name}.csv',low_memory=False)
        before.extend(qualified(c,prior))
        moves = qualified(c,q)
        after.extend(moves)
        if c.name==primary:
            e = entries(c,q,moves)
            walk = crosswalk(original,q,e)
            print(e.groupby('outcome').agg(n=('track_id','size'),seen=('observed','sum'),
                        gaps=('missing','sum'),parts=('parts','sum')))
            print(e[e.outcome.str.startswith('ends')].to_string(index=False))
    report(labels,trial)
    for earlier,folder in [(before,trial),(old,trial/'against-original')]:
        folder.mkdir(exist_ok=True)
        movements(earlier,after,folder)
        comparisons = pd.read_csv(folder/'comparisons.csv')
        if (comparisons.status.eq('same').sum()!=len(earlier) or
                not comparisons.status.isin(['same','new']).all()):
            raise ValueError('A prior movement changed')
    if not pd.read_csv(trial/'shared-ids.csv').empty:
        raise ValueError('Marked bodies sharing a label')
    links.to_csv(trial/'links.csv',index=False)
    points.to_csv(trial/'provenance.csv',index=False)
    for number,v in tracks.items():
        v.to_csv(trial/f'input-{number}.csv',index=False)
    items = [dict(clip=z.clip,track_id=z.track,piece=z.piece,origin=z.origin,
                  destination=z.destination,first=z.path.source_frame.iloc[0],
                  last=z.path.source_frame.iloc[-1],samples=len(z.path),
                  from_boxes=z.path.source.eq('detector').sum()) for z in after]
    pd.DataFrame(items).to_csv(trial/'movements.csv',index=False)
    walk.to_csv(trial/'crosswalk.csv',index=False)
    e.to_csv(trial/'entries.csv',index=False)


if __name__=='__main__':
    run()
