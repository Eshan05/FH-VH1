"""Frozen motion comparison plus midpoint splits and nearest-family counterexamples."""
from continuity_source import out, primary, clips, stride, pd, np
from continuity_score import report, check, control, qualified, movements
from continuity_links import Path, choices, test, exclusive, combine

trial = out/'motion'


def controls(t,gaps=(0,1,3,5,8,12)):
    pieces = {}
    for k,g in t.sort_values(['track_id','source_frame']).groupby('piece'):
        if len(g)<5:
            continue
        assert g.track_id.nunique()==1 and g.source_frame.diff().dropna().eq(stride).all()
        pieces[k] = Path(int(g.track_id.iat[0]),g.class_name.eq('motorcycle').all(),
                         g.source_frame.to_numpy(),g[['x','y']].to_numpy())
    right = {}
    for path in pieces.values():
        for i in range(len(path.times)-4):
            key = path.times[i],path.small
            q = Path(path.tag,path.small,path.times[i:i+5],path.xy[i:i+5])
            right.setdefault(key,[]).append(q)
    for p in pieces.values():
        for gap in gaps:
            if len(p.times)<10+gap:
                continue
            i = (len(p.times)-gap)//2
            end = i+gap
            a = Path(p.tag,p.small,p.times[i-5:i],p.xy[i-5:i])
            opts = right[p.times[end],p.small]
            b, = [q for q in opts if q.tag==p.tag]
            other = [q for q in opts if q.tag!=p.tag]
            subjects = [('same',b)]
            if other:
                subjects.append(('swap',min(other,key=lambda o:np.linalg.norm(o.xy[0]-b.xy[0]))))
            for kind,c in subjects:
                result = test(a,c)
                yield dict(gap=gap,kind=kind,small=p.small,a=p.tag,b=c.tag,end=a.end,start=c.start,
                        truth_distance=np.linalg.norm(b.xy[0]-c.xy[0]),motion=result is not None)


def main():
    trial.mkdir(exist_ok=True)
    labels,decisions,tests,refs,changed = [],[],[],[],[]
    for clip in clips():
        df = control(clip,'boxes')
        options = pd.DataFrame(choices(df))
        chosen = exclusive(options)
        if len(options):
            options['unique'] = options.index.isin(chosen.index)
            decisions.append(options.assign(clip=clip.name))
        data = combine(df,chosen)
        data.to_csv(trial/f'input-{clip.name}.csv',index=False)
        labels.extend(check(clip,data,'motion'))
        refs.extend(qualified(clip,df))
        changed.extend(qualified(clip,data))
        print('Clip, proposals, unambiguous, shared rows:',clip.name,len(options),len(chosen),len(df)-len(data),flush=True)
        if clip.name!=primary:
            tests.extend(dict(clip=clip.name,**q) for q in controls(df))
    pd.concat(decisions,ignore_index=True).to_csv(trial/'links.csv',index=False)
    pairs = pd.DataFrame(tests)
    pairs.to_csv(trial/'controls.csv',index=False)
    print(pairs.groupby(['kind','gap']).motion.agg(['size','sum']))
    report(labels,trial)
    movements(refs,changed,trial)


if __name__=='__main__':
    main()
