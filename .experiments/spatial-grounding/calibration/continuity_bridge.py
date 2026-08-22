"""Raw video follow-up on every longer motion candidate and held positions."""
import sys
from continuity_gaps import read, score, optical, detect, proposals, clips, out
from continuity_source import pd, np, cv2, stride

trial = out/'bridge'


def tasks():
    natural = pd.read_csv(out/'long'/'natural.csv')
    rows = []
    gaps = sorted(natural.gap.unique())
    n = 0
    for j,c in enumerate(clips()):
        t = read(c)
        t = t[t.class_name.ne('motorcycle')]
        events = []
        for z in natural[natural['clip']==c.name].itertuples():
            p = t[t.track_id.eq(z.a)&t.source_frame.eq(z.end)].iloc[0]
            q = t[t.track_id.eq(z.b)&t.source_frame.eq(z.start)].iloc[0]
            events.append(('gap',p,q))
        if j>0:
            # Test the longest straight-line displacement among continuous
            # big-body pieces; independent of recovery and the visual marks.
            gapsize = gaps[(j-1)%len(gaps)]
            candidates = []
            for _,v in t.groupby('piece'):
                if len(v)<gapsize+10:
                    continue
                i = (len(v)-gapsize)//2
                p,q = v.iloc[i-1],v.iloc[i+gapsize]
                d = np.hypot(p.x-q.x,p.y-q.y)
                if d<=240:
                    candidates.append((d,p,q))
            _,p,q = max(candidates,key=lambda item:item[0])
            events.append(('hidden',p,q))
        for sample,p,q in events:
            opts = t[t.source_frame.eq(q.source_frame)&~t.track_id.isin([p.track_id,q.track_id])]
            ix = np.hypot(opts.x-q.x,opts.y-q.y).idxmin()
            for test,v in [('actual',q),('swapped',opts.loc[ix])]:
                rows.append(dict(clip=c.name,case=n,sample=sample,trial=test,track_id=p.track_id,
                         first=p.source_frame,last=q.source_frame,vehicle='four',
                         missing=(q.source_frame-p.source_frame)//stride-1,
                         x0=p.x,y0=p.y,x1=v.x,y1=v.y,next_id=v.track_id))
            n += 1
    return pd.DataFrame(rows)


if __name__=='__main__':
    cv2.setNumThreads(2)
    trial.mkdir(exist_ok=True)
    target = trial/'cases.csv'
    if not target.exists():
        tasks().to_csv(target,index=False)
    q = pd.read_csv(target)
    if 'flow' in sys.argv:
        if not (trial/'cached.csv').exists():
            proposals(q,trial)
        if not (trial/'carry.csv').exists():
            optical(q,trial)
        score(q,False,trial)
    if 'retile' in sys.argv:
        if not (trial/'proposals.csv').exists():
            detect(trial,matrices={f:mat for c in clips() for f,mat in c.mats.items()})
        score(q,True,trial)
