"""Score pre-marked source images on new, time-disjoint pieces. No fitting here."""
from pathlib import Path

from junction_transfer import extra,schedule,stride
from junction_gates import cross_sections,qualified,MODELS,A,without_window,layout
from approach_paths import intervals,DWELL
from approach_audit import match,TOL
from junction_views import np,pd,cv2,save,FPS,WINDOWS,dest
from road_draw import INK,LIGHT,TURNS,GOLD,BG,titles,text

MARKS = Path(__file__).with_name('junction_marks.csv')
LABELS = {'m':'median','o':'outer','n':'NW half','s':'SE half'}
RESULTS = ['agree','withheld','missing','wrong arm','opposite']


def prior(k):
    ok = pd.Series(False,index=k.index)
    for g in intervals(k[k['where'].ne('')],stride,['link','map_part','where']):
        if (g.source_frame.iloc[-1]-g.source_frame.iloc[0])/FPS>=DWELL:
            ok.loc[g.index] = True
    return ok


def spread(k,obs,windows):
    # Do not let a single valid window label the rest of its piece.
    keys = ['piece','source_frame']
    by = pd.MultiIndex.from_frame(k[keys])
    votes = {}
    for r in windows.itertuples():
        for f in range(r.first,r.last+1,stride):
            key = (r.piece,f)
            value = (r.link,r.label,r.end)
            if votes.setdefault(key,value)!=value:
                raise ValueError('Conflicting windows')
    out = pd.DataFrame([votes.get(z,('','','')) for z in by],index=k.index,
                       columns=['gate_arm','gate_side','gate_direction'])
    if not out.loc[out.gate_arm.ne('')].index.isin(obs.index).all():
        raise ValueError('Filled a gap')
    return out


def answers(k,mode):
    use = k['where'].ne('') if mode=='primary point' else prior(k)
    t = k.copy()
    t['answer'] = t['where'].where(use,'')
    t['arm'] = t.link.where(use,'')
    t['support'] = t.basis.where(use,'')
    if mode in MODELS:
        obs = cross_sections(k,mode)
        windows = qualified(obs,stride)
        g = spread(k,obs,windows)
        t = t.join(g)
        different = use&g.gate_side.ne('')&((g.gate_side!=t.answer)|(g.gate_arm!=t.arm))
        if different.any():
            raise ValueError('Primary contradiction, do not merge')
        new = ~use&g.gate_side.ne('')
        t.loc[new,'answer'] = g.gate_side
        t.loc[new,'arm'] = g.gate_arm
        t.loc[new,'support'] = np.where(g.gate_arm[new].eq(A),'mouth','approach side')
    return t


def checks(m,k,method,tol):
    r = match(m,k,tol).reset_index(drop=True)
    v = k.reindex(r.match).reset_index(drop=True)
    r['method'] = method
    r['tolerance'] = tol
    r['track_id'] = v.track_id.astype('Int64')
    r['piece'] = v.piece.astype('Int64')
    r['answer'],r['arm'],r['support'] = v.answer.fillna(''),v.arm,v.support
    r['result'] = np.select([r.match.eq(-1),r.answer.eq(''),r.mark.eq('p'),r.mark.eq('?'),
                             r.arm.ne(r.expected),r.answer.eq(r.mark.map(LABELS))],
                            ['missing','withheld','on parked','on unclear','wrong arm','agree'],'opposite')
    return r.drop(columns='match')


def numbers(t):
    q = t[t.mark.isin(LABELS)]
    n = dict(clear=len(q),**q.result.value_counts().reindex(RESULTS,fill_value=0).to_dict())
    n.update(unclear=t.mark.eq('?').sum(),on_unclear=t.result.eq('on unclear').sum(),
             parked=t.mark.eq('p').sum(),on_parked=t.result.eq('on parked').sum())
    return n


def draw(q):
    palette = {'agree':TURNS['through'],'missing':(86,93,255),'withheld':GOLD,
               'on unclear':(225,130,248),'on parked':(86,93,255)}
    for f,g in q.groupby('source_frame'):
        raw = cv2.imread(str(extra/f'raw-{f}.png'))
        for r in g.itertuples():
            c = palette.get(r.result,(70,70,250))
            if r.mark in ('p','?') and r.result not in ('on unclear','on parked'):
                c = LIGHT
            for color,size in [(BG,4),(c,2)]:
                cv2.circle(raw,(r.sheet_x,r.sheet_y),12,color,size,16)
        card = cv2.copyMakeBorder(raw,0,44,0,0,cv2.BORDER_CONSTANT,value=BG)
        labels = [text(14,534,f'Frame {f}',17,INK)]
        for j,s in enumerate(['agree','withheld','missing','unclear / parked','on unclear']):
            labels.append(text(166+145*j,534,s,16,palette.get(s,LIGHT)))
        titles(card,labels)
        save(extra/f'scored-{f}.jpg',card)


def load(clip):
    k = pd.read_csv(extra/f'input-{clip}.csv')
    k = k[~k.class_name.isin(['person','bicycle'])].copy().reset_index(drop=True)
    for col in ['link','where','basis']:
        k[col] = k[col].fillna('')
    return k


def main():
    m = pd.read_csv(MARKS).rename(columns={'frame':'source_frame'})
    m['x'],m['y'] = m.sheet_x-48+1370,m.sheet_y-32-100
    m['expected'] = m.sector.replace({'A':A})
    m['pick'] = m.index+1
    trials = []
    for clip,seq in schedule().items():
        k = load(clip)
        h = m[m.source_frame.isin(seq)]
        if set(h.source_frame)!=set(seq[5::10]):
            raise ValueError('Missing frame')
        for mode in ['primary point','primary stable',*MODELS]:
            t = answers(k,mode)
            for tol in [TOL,TOL*.75,TOL*.5]:
                trials.append(checks(h,t,mode,tol).assign(clip=clip))
            if mode=='consensus':
                t.to_csv(extra/f'positions-{clip}.csv',index=False)
    all_picks = pd.concat(trials,ignore_index=True)
    all_picks.to_csv(extra/'picks.csv',index=False,float_format='%.5f')
    rows = []
    for (clip,method,tol),v in all_picks.groupby(['clip','method','tolerance']):
        for arm,q in [('all',v),*v.groupby('sector')]:
            rows.append(dict(clip=clip,method=method,tolerance=tol,arm=arm,**numbers(q)))
    scores = pd.DataFrame(rows)
    scores.to_csv(extra/'scores.csv',index=False)
    view = scores[scores.arm.eq('all')&scores.tolerance.eq(TOL)]
    print(view.drop(columns=['tolerance','arm']).to_string(index=False))
    chosen = all_picks[all_picks.method.eq('consensus')&all_picks.tolerance.eq(TOL)]
    draw(chosen)
    print('Results by arm',chosen[chosen.mark.isin(LABELS)].groupby(['sector','result']).size())


def opening_transfer():
    from junction_boxes import windows
    from junction_video import turn_name
    table = pd.read_csv(dest/'additional.csv')
    rows = []
    for root,clip,seq in windows():
        periods = [j for j,(a,b) in enumerate(WINDOWS) if a<seq[-1]/FPS and b>seq[0]/FPS]
        if len(periods)>1:
            raise ValueError('Clip overlaps multiple survey periods')
        omit = periods[0] if periods else None
        ref = layout()[A] if omit is None else without_window(omit)
        k = pd.read_csv(root/f'input-{clip}.csv')
        k = k[~k.class_name.isin(['person','bicycle'])]
        eligible = table[table['clip'].eq(clip)&(table.origin.eq(A)|table.destination.eq(A))]
        views = {m:cross_sections(k,m,omit_window=omit) for m in MODELS}
        for e in eligible.itertuples():
            end,gate,step = ('in',e.entry_frame,-stride) if e.origin==A else ('out',e.exit_frame,stride)
            frames = range(gate,gate+4*step,step)
            row = dict(clip=clip,track_id=e.track_id,piece=e.piece,source_frame=gate,
                       turn=turn_name(e.origin,e.destination),end=end,
                       omitted=omit if omit is not None else -1,
                       flow_mid=(ref['near']+ref['rim'])/2,
                       texture_mid=sum(ref['surfaces'][0][:2])/2)
            for method,q in views.items():
                seen = q[q.piece.eq(e.piece)&q.gate.eq(A)&q.source_frame.isin(frames)]
                if method=='consensus' and len(seen)!=4:
                    raise ValueError('Missing gate observation')
                votes = qualified(seen,stride)
                if not votes.empty and (len(votes)!=1 or votes.end.item()!=end):
                    raise ValueError('Inconsistent opening direction')
                row[method] = votes.label.item() if len(votes) else ''
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(dest/'opening-transfer.csv',index=False,float_format='%.6f')
    print(t.assign(**{m:t[m].ne('') for m in MODELS}).groupby('turn').agg(
        n=('clip','size'),motion=('motion','sum'),texture=('texture','sum'),both=('consensus','sum')))
    print(t.groupby(['turn','end','consensus']).size().to_string())


if __name__=='__main__':
    import sys
    opening_transfer() if '--opening' in sys.argv else main()
