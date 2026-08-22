"""Add corroborated visible measurements to the linked map; do not change IDs."""
from continuity_source import out,pd,np
from continuity_views import trial as source
from continuity_traffic import run

trial = out/'result'


def additions():
    results = pd.read_csv(source/'decisions.csv')
    vote = results[results['mode'].eq('vote')]
    if vote.loc[vote.trial.eq('swapped'),'accepted'].any():
        raise ValueError('A substituted endpoint received a detection')
    q = vote[vote.accepted].merge(pd.read_csv(source/'carry.csv'),
             on=['case','trial','source_frame'],validate='one_to_one')
    q['distance'] = np.maximum(np.hypot(q.x-q.ax,q.y-q.ay),np.hypot(q.x-q.bx,q.y-q.by))
    q['retain'] = q.distance.le(6)
    q.to_csv(source/'quality.csv',index=False)
    hidden = q[q['sample'].eq('hidden')&q.retain]
    print('Hidden',len(hidden),'median and max error:',hidden.error.median(),hidden.error.max())
    if hidden.empty or not hidden.error.le(6).all():
        raise ValueError('Position quality outside release guard')
    rows = []
    for z in q[q['sample'].eq('gap')&q.retain].itertuples():
        if z.votes<2 or z.score<.35 or z.clearance<=24 or z.trial!='actual':
            raise ValueError('Incomplete detection evidence')
        rows.append(dict(clip=z.clip,track_id=z.track_id,source_frame=z.source_frame,source='detector',
                 stage='views',case=z.case,x=z.x,y=z.y,detector_class=z.name,crop='640',
                 view=int(z.view),box=int(z.box),confidence=z.score,source_delta=np.hypot(z.ax-z.bx,z.ay-z.by)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    if (trial/'entries.csv').exists():
        raise FileExistsError(trial)
    run(trial,additions())
