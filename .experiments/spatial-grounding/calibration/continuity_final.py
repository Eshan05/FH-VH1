"""Detection-backed candidate and separate optical sensitivity check."""
from continuity_source import clips, out, pd, np, stride, primary
from continuity_boxes import assign_pieces
from continuity_score import control, report, qualified, movements, check
from east_extent import outer
from east_approach import INBOUND, OUTBOUND, section

trial = out/'measured'
diagnostic = out/'image-supported'


def recoveries():
    parts = []
    for stage in ['gaps','bridge']:
        p = pd.read_csv(out/'optical'/f'{stage}-12.csv')
        if (p.trial.eq('swapped')&(p['pass']|p.verified)).any():
            raise ValueError('A substituted endpoint received credit')
        v = p[p['sample'].eq('gap')&p.trial.eq('actual')].copy()
        if stage=='bridge':
            # Image resemblance alone cannot reunite a long break.
            # Retain a connection only if every missing sample has a box
            # confirmed by both flows and there is no competing assignment.
            q = pd.read_csv(out/'spaced'/'natural.csv')
            chosen = {(r.clip,r.a,r.b) for r in q[q.selected].itertuples()}
            full = {(r.clip,r.track_id,r.next_id) for r in v[v.whole].itertuples()}
            if not chosen<=full:
                raise ValueError('Long join lacks one or more detections')
            v = v[[(r.clip,r.track_id,r.next_id) in chosen for r in v.itertuples()]]
        parts.append(v.assign(stage=stage))
    return pd.concat(parts,ignore_index=True)


def restored(t,r,flow=False):
    # A fresh box is not an inferred track update. Keep both its observed
    # class and the anchor class, and do not invent an original ID for it.
    points = []
    observed = t.assign(source='tracker',stage='',case=np.nan,detector_class='',
                        crop=np.nan,confidence=np.nan,source_delta=np.nan)
    for row in r.to_dict('records'):
        box = row['pass']
        if not (box or (flow and row['verified'])):
            continue
        tag,first,last = row['track_id'],row['first'],row['last']
        anchors = t[t.track_id.eq(tag)&t.source_frame.isin([first,last])]
        if len(anchors)!=2 or not first<row['source_frame']<last:
            raise ValueError('Lacking two observed endpoints')
        x,y = (row['x'],row['y']) if box else (row['cx'],row['cy'])
        points.append(dict(clip=row['clip'],source_frame=row['source_frame'],track_id=tag,x=x,y=y,
                    class_name=anchors.class_name.iloc[0],observed_id=np.nan,original_piece=np.nan,
                    source='detector' if box else 'image motion',stage=row['stage'],case=row['case'],
                    detector_class=row['kind'] if box else '',crop=row['how'] if box else np.nan,
                    confidence=row['score'] if box else np.nan,source_delta=row['delta']))
    q = pd.concat([observed,pd.DataFrame(points)],ignore_index=True) if points else observed
    for p in points:
        near = q[q.source_frame.eq(p['source_frame'])&q.track_id.ne(p['track_id'])]
        if (np.hypot(near.x-p['x'],near.y-p['y'])<=24).any():
            raise ValueError('New observation crowded after combining experiments')
    return assign_pieces(q)


def entries(c,t,routes):
    x = pd.DataFrame(outer(t))
    rows = []
    for z in x.dropna(subset=['upstream']).itertuples():
        f = int(z.upstream)
        q = t[t.track_id.eq(z.track_id)&t.source_frame.ge(f)]
        m = [u for u in routes if u.track==z.track_id and u.origin==INBOUND
             and u.path.source_frame.min()>=f]
        if len(m)>1:
            raise ValueError('Ambiguous exit')
        dest = m[0].destination if m else ''
        last = int(q.source_frame.max())
        stop = 'at cutoff' if last==c.frames[-1] else (
            'ends early' if q.x.max()<section(INBOUND).x.max() else 'ends near junction')
        if not pd.isna(z.downstream):
            stop = 'far exit'
        elif dest=='south':
            stop = 'side turn'
        elif dest=='NW-W':
            stop = 'return'
        elif dest and dest!=OUTBOUND:
            stop = 'other movement'
        missing = (last-f)//stride+1-len(q)
        rows.append(dict(track_id=z.track_id,kind=z.kind,upstream=f,last=last,
                    downstream=z.downstream,observed=len(q),parts=q.piece.nunique(),
                    missing=missing,last_x=q.x.iloc[-1],last_y=q.y.iloc[-1],strict_exit=dest,
                    from_boxes=q.source.eq('detector').sum(),outcome=stop,cutoff=last==c.frames[-1]))
    return pd.DataFrame(rows)


def audit():
    trial.mkdir(exist_ok=True)
    diagnostic.mkdir(exist_ok=True)
    added = recoveries()
    added.to_csv(trial/'provenance.csv',index=False)
    before,after,labels,aux = [],[],[],[]
    for clip in clips():
        data = pd.read_csv(out/'arrival'/f'input-{clip.name}.csv')
        r = added[added['clip'].eq(clip.name)]
        a = restored(data,r)
        b = restored(data,r,True)
        for folder,t,rows in [(trial,a,labels),(diagnostic,b,aux)]:
            t.to_csv(folder/f'input-{clip.name}.csv',index=False)
            rows.extend(check(clip,t,folder.name))
        original = control(clip,'original')
        before.extend(qualified(clip,original))
        moves = qualified(clip,a)
        after.extend(moves)
        if clip.name==primary:
            records = entries(clip,a,moves)
            records.to_csv(trial/'entries.csv',index=False)
            print(records.groupby('outcome').agg(n=('track_id','size'),points=('observed','sum'),
                  gaps=('missing','sum'),filled=('from_boxes','sum'),splits=('parts','sum')))
            print(records[records.outcome.str.startswith('ends')].to_string(index=False))
            print('All detector rows:',a.source.value_counts().to_dict())
    report(labels,trial)
    report(aux,diagnostic)
    movements(before,after,trial)
    details = [dict(clip=p.clip,track_id=p.track,piece=p.piece,origin=p.origin,
                    destination=p.destination,first=p.path.source_frame.iloc[0],
                    last=p.path.source_frame.iloc[-1],samples=len(p.path),
                    from_boxes=p.path.source.eq('detector').sum()) for p in after]
    pd.DataFrame(details).to_csv(trial/'movements.csv',index=False)


if __name__=='__main__':
    audit()
