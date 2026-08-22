"""Transfer pavement and stream estimates to the existing tracks. Never change lane IDs."""
from approach_views import (np, pd, base, S, T, en, transform, matrices, PULSE,
                            REPLAY, lanes, interp, PPM, FPS)
from approach_modes import faces, sample, EDGE, BAND_GUARD
from road_metrics import station


def replay():
    k = pd.read_csv(REPLAY)
    k[['x','y']] = transform(S,en(k[['lon','lat']]))
    k['clip'] = 'replay'
    return k


def earlier(use_riders=False):
    k = pd.read_csv(PULSE)
    if use_riders:
        r = pd.read_csv(base/'pulse-riders.csv').rename(columns={
            'frame':'source_frame','x':'center_x','y':'center_y'})
        r['class_name'] = 'motorcycle'
        r['track_id'] = 10000+r.id
        if k.track_id.max()>=10000:
            raise ValueError('Rider IDs overlap original tracks')
        k = pd.concat([k[~k.class_name.eq('motorcycle')],r],ignore_index=True)
    mats = matrices()
    for f, g in k.groupby('source_frame'):
        k.loc[g.index,['x','y']] = transform(S @ T @ mats[f],g[['center_x','center_y']])
    k = k[['source_frame','track_id','class_name','x','y']].copy()
    k['link'] = ''
    for name, _, p in faces():
        r = sample(k,p)
        hit = r.between(0,1)
        if k.link[hit].ne('').any():
            raise ValueError('Overlapping carriageways')
        k.loc[hit,'link'] = name
    k['clip'] = 'earlier'
    return k


def classify(r, split, guard=BAND_GUARD):
    good = (r>=EDGE)&(r<=1-EDGE)
    return np.select([good & (r<split-guard),good & (r>split+guard)],['median','outer'],'')


def paint_link(k):
    local = k.loc[k.lane.notna(),'link'].unique()
    if len(local)!=1:
        raise ValueError('Expected a single previously measured section')
    return local[0]


def directed(g, sign, width):
    # A short, static or turning patch near the edge does not establish a link.
    dx = np.diff(g.x)*sign
    dy = g.y.iloc[-1]-g.y.iloc[0]
    return ((g.source_frame.iloc[-1]-g.source_frame.iloc[0])/FPS>=.6 and
            dx.sum()>=width/2 and np.all(dx>0) and abs(dy)<dx.sum()/3)


def recover(k):
    """Only reconsider outside observations where the measured road is wider."""
    k['original_state'] = k.state
    k['link_basis'] = np.where(k.link.notna(),'prior','')
    step = int(k.groupby('piece').source_frame.diff().mode().iloc[0])
    choices, fields = [],'link approach travel direction gate_course_deg osm_way'.split()
    for name,segment,p in faces():
        r, alt = sample(k,p),sample(k,p,'unmasked_y')
        eligible = k.state.eq('outside') & k.link.isna() & r.between(EDGE,1-EDGE) & alt.between(EDGE,1-EDGE)
        if not eligible.any():
            continue
        meta = k.loc[k.link.eq(name),fields].drop_duplicates()
        if len(meta)!=1:
            raise ValueError('Inconsistent link metadata')
        sign = 1 if meta.direction.iloc[0]=='E' else -1
        width = float(np.median(np.abs(p.edge_y-p.median_y)))
        d = k[eligible].sort_values(['piece','source_frame'])
        runs = (d.piece.ne(d.piece.shift()) | d.source_frame.diff().ne(step)).cumsum()
        for _,g in d.groupby(runs):
            ok = directed(g,sign,width)
            choices.append([name,segment,g.track_id.iloc[0],g.piece.iloc[0],len(g),
                            g.source_frame.iloc[0],g.source_frame.iloc[-1],
                            (g.x.iloc[-1]-g.x.iloc[0])*sign/PPM,ok])
            if ok:
                for col in fields:
                    k.loc[g.index,col] = meta[col].iloc[0]
                k.loc[g.index,'state'] = 'corridor'
                k.loc[g.index,'link_basis'] = 'surface and motion'
    cols = 'link segment track_id piece rows first last advance_m accepted'.split()
    pd.DataFrame(choices,columns=cols).to_csv(base/'link-review.csv',index=False,float_format='%.3f')


def painted(k, link):
    data = {l:(transform(S,a),transform(S,b)) for l,a,b in lanes()}
    median, stripe = data['median']
    edge = data['outer'][1]
    m = k.link.eq(link)
    g = k[m]
    near, divider, far = (interp(line,g.x) for line in (median,stripe,edge))
    # The existing lane polygons have oblique end caps. Do not extend any
    # boundary beyond its measured x-range merely to calculate an offset.
    k.loc[m,'u'] = (g.y-near)/(far-near)
    k.loc[m,'delta'] = (g.y-divider)/(far-near)
    k.loc[m,'basis'] = 'paint'
    k.loc[m,'map_part'] = 1
    k.loc[m,'section_m'] = station(g[['x','y']].to_numpy(),stripe[np.argsort(stripe[:,0])])/PPM
    k.loc[m,'where'] = g.lane.fillna('')
    k.loc[m,'reason'] = np.select([g.lane.notna(), g.candidate_lane.notna()],
                                   ['assigned','margin'], 'off measured lanes')
    # A crossing can temporarily have no lane but must cross a real interior stripe.
    k.loc[m,'interior'] = g.candidate_lane.notna() & np.isfinite(k.loc[m,'delta'])


def assign(k, confirmed):
    mode = pd.read_csv(base/'modes.csv').set_index('link')
    paint = pd.read_csv(base/'paint.csv').set_index('link').supported
    if not paint.get(confirmed,False):
        raise ValueError('Paint control did not reproduce; review prior layers')
    k['basis'],k['reason'] = '', 'off main links'
    k['map_part'],k['interior'] = 0,False
    k['u'],k['delta'],k['section_m'] = np.nan,np.nan,np.nan
    for name in ('where','geometric','occupancy','side','stream'):
        k[name] = ''
    for name,seg,p in faces():
        if name==confirmed:
            continue
        region = k.link.eq(name)
        strong = mode.loc[name,'supported']
        k.loc[region,'basis'] = 'streams' if strong else 'geometry'
        k.loc[region & k.map_part.eq(0),'reason'] = 'outside section'
        g = k[region & k.x.between(p.x.min(),p.x.max())]
        if not len(g):
            continue
        r, alt = sample(g,p),sample(g,p,'unmasked_y')
        middle = (p.median_y+p.edge_y)/2
        direction = 1 if name.endswith('-E') else -1
        axis = np.column_stack([p.x,middle])[::direction]
        s = station(g[['x','y']].to_numpy(),axis)/PPM
        width = np.interp(g.x,p.x,np.abs(p.edge_y-p.median_y))
        cap = np.minimum(g.x-p.x.min(),p.x.max()-g.x) < EDGE*width
        f = mode.loc[name,'split']
        split = f if strong else .5
        equal, proposed = classify(r,.5), classify(r,f)
        alt_side = classify(alt,.5)
        selected = classify(r,split)
        wrong = (g.motion.ne('uncertain') & g.motion.ne(g.direction)).to_numpy() if 'motion' in g else np.zeros(len(g),bool)
        clear = r.between(EDGE,1-EDGE)&alt.between(EDGE,1-EDGE)
        reason = np.select([wrong,cap,~clear,selected=='',(equal!=selected)|(alt_side!=selected)],
                           ['opposite motion','end','road edge','margin','edge sensitivity'],'assigned')
        chosen = np.where(reason=='assigned',selected,'')
        k.loc[g.index,'map_part'] = seg
        k.loc[g.index,'u'] = r
        k.loc[g.index,'delta'] = r-split
        k.loc[g.index,'section_m'] = s
        k.loc[g.index,'interior'] = clear & ~cap & ~wrong
        k.loc[g.index,'reason'] = reason
        k.loc[g.index,'geometric'] = np.where(wrong|cap,'',equal)
        k.loc[g.index,'occupancy'] = np.where(wrong|cap,'',proposed)
        k.loc[g.index,'side'] = chosen
        if strong:
            k.loc[g.index,'stream'] = chosen
        k.loc[g.index,'where'] = chosen
    if 'lane' in k:
        painted(k,confirmed)
    return k


def main():
    from approach_extension import apply_cap, review
    k = replay()
    link = paint_link(k)
    recover(k)
    assign(k,link)
    apply_cap(k)
    review(k)
    k['osm_way'] = k.osm_way.astype('Int64')
    k.to_csv(base/'positions.csv',index=False,float_format='%.8f')
    hold = assign(earlier(),link)
    hold.to_csv(base/'earlier.csv',index=False,float_format='%.6f')
    riders = assign(earlier(True),link)
    riders.to_csv(base/'earlier-riders.csv',index=False,float_format='%.6f')
    for _,data in k[k.basis.ne('')].groupby(['link','basis']):
        print(data.link.iloc[0],data.basis.iloc[0],len(data),data['where'].value_counts().to_dict(),
              data.reason.value_counts().to_dict())
    print('Original painted labels preserved:',k.lane.notna().sum())
    print('Earlier transfer',hold[hold.side.ne('')].groupby(['link','side']).size().to_dict())
    print('Rider transfer',riders[riders.side.ne('')].groupby(['link','side']).size().to_dict())


if __name__=='__main__':
    main()
